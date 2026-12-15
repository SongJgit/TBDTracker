"""Batched wrapper around a shared learned filter (filternet KNet / PKNet / ...).

``BaseKNet`` gives every tracklet its own state stash and rebinds it onto the
shared module with ``_get_attribute``/``_put_attribute`` before each step, so a
frame with N active tracks issues N batch=1 forwards. Each forward is only tens
of kernels, so what dominates is launch overhead and the per-track blocking
device->host sync in ``postprocess``: measured on DanceTrack val seq 0004 that is
~0.31 ms per track per frame, i.e. 88% of total tracking time.

``BatchedKNetBank`` holds every per-track tensor in one dense row per slot, so a
frame is a handful of ``index_select`` / ``index_copy_`` calls plus one forward
per phase, regardless of N.

The filter itself is reused verbatim. That is possible because every tensor the
model exposes through ``_get_attribute`` carries a batch axis, and because all
history reads inside the models are right aligned -- so keeping every slot at a
constant ``buffer_size`` width, left filled with its oldest state, is value
preserving.
"""
import numpy as np
import torch

# GRU hidden tensors are [seq, batch, hidden]; everything else is [batch, ...].
_BATCH_AXIS_ONE = {'h_P', 'h_Q', 'h_S', 'hn', 'h_n'}
# Tensors whose trailing axis is a time window.
_TIME_KEYS = ('buffer', )
# Matches KalmanNet's default buffer_size; older columns are never read.
_BUFFER_CAP = 50

# Reorder indices of the CV state [x, x', y, y', w, w', h, h'].
_CV_TO_XYWH = [0, 2, 4, 6, 1, 3, 5, 7]
_CV_TO_MODEL = [0, 4, 1, 5, 2, 6, 3, 7]


def _batch_axis(key):
    return 1 if key in _BATCH_AXIS_ONE else 0


def _is_time_padded(key, axis):
    return axis == 0 and any(t in key for t in _TIME_KEYS)


def _extend_axis(tensor, axis, old, new):
    """Grow a tensor along its batch axis; contents of new rows are unused."""
    if new <= old:
        return tensor
    shape = list(tensor.shape)
    shape[axis] = new - old
    return torch.cat([tensor, torch.empty(shape, dtype=tensor.dtype, device=tensor.device)], dim=axis)


def _left_replicate_pad(tensor, target_t):
    t = tensor.shape[-1]
    if t >= target_t:
        return tensor[..., -target_t:]
    return torch.cat([tensor[..., :1].expand(*tensor.shape[:-1], target_t - t), tensor], dim=-1)


class _KF:
    """Covariance is inert for the learned filters but CMC reads ``kf.P``."""

    def __init__(self):
        self.P = np.zeros((8, 8), dtype=np.float32)


class _StateView:
    """``tracklet.motion_model.kf`` with ``.x`` backed by the shared bank.

    Reading ``.x`` is what flushes pending steps. Trackers predict every track
    and only then compute distances, so that first read forms a natural batch
    boundary and the N predicts collapse into one forward.
    """

    __slots__ = ('bank', 'slot', 'kf')

    def __init__(self, bank, slot):
        self.bank = bank
        self.slot = slot
        self.kf = _KF()

    @property
    def x(self):
        # Only flush when THIS slot has queued work. Tracklet.tlwh reads kf.x
        # unconditionally, including for detection-only tracklets that were just
        # initialised; flushing on every such read would slice the update phase
        # back into one batch per track.
        if self.bank.is_pending(self.slot):
            self.bank.flush()
        return self.bank.kf_np[self.slot]

    @x.setter
    def x(self, value):
        self.bank.set_state(self.slot, value)


class BatchedKNetBank:
    """Dense slot pool holding one filter shared by every tracklet."""

    def __init__(self, model, capacity=256):
        self.model = model
        self.device = next(model.parameters()).device
        self.capacity = 0
        self.requested = capacity
        self.dense = {}  # key -> [capacity, ...] tensor, batch axis per _batch_axis
        self.kf_np = np.zeros((0, 8), dtype=np.float32)
        self.kf_gpu = torch.zeros((0, 8), dtype=torch.float32, device=self.device)
        self._free_slots = []
        self._next_slot = 0
        self._pending_predict = []
        self._pending_update = []
        self._pending_slots = set()
        # Slots whose true history is shorter than the widest right-aligned window
        # the model reads *without* checking the length first. Left-padding them to
        # the pool width would hand the model a longer window than it would see
        # per-track, so they step alone until they mature. Windows that the model
        # already self-pads with left replication (PatchKalmanNet's memory_size
        # branch) are padding-invariant and must NOT count here, or tracks are held
        # out of the batch for no reason. A model declares its floor via
        # ``pooled_min_history``; the fallback keeps an undeclared model conservative.
        need = max(3, int(getattr(model, 'correction_seq_len', 0)),
                   int(getattr(model, 'memory_size', 0)))
        self._window = int(getattr(model, 'pooled_min_history', need))
        self._young = {}  # slot -> per-slot attribute dict at true length
        self.stats = {'predict_batches': 0, 'update_batches': 0, 'inits': 0, 'rows_predict': 0, 'young_steps': 0}

    # ------------------------------------------------------------------ slots
    def _grow(self, need):
        """Enlarge the dense bank, keeping existing rows intact."""
        if need < self.capacity:
            return
        old = self.capacity
        new_cap = max(self.requested, old * 2, need + 1)
        kf_np = np.zeros((new_cap, 8), dtype=np.float32)
        kf_np[:old] = self.kf_np
        self.kf_np = kf_np
        self.kf_gpu = _extend_axis(self.kf_gpu, 0, old, new_cap)
        self.dense = {k: _extend_axis(v, _batch_axis(k), old, new_cap) for k, v in self.dense.items()}
        self.capacity = new_cap

    def claim(self):
        self._grow(self._next_slot)
        if self._free_slots:
            return self._free_slots.pop()
        slot = self._next_slot
        self._next_slot += 1
        return slot

    def release(self, slot):
        self._free_slots.append(slot)
        self._pending_slots.discard(slot)
        self._young.pop(slot, None)
        self._pending_predict = [it for it in self._pending_predict if it[0] != slot]
        self._pending_update = [it for it in self._pending_update if it[0] != slot]

    # ------------------------------------------------------------ normalisation
    def configure_size(self, img_size):
        if getattr(self, 'img_size', None) == tuple(img_size):
            return
        self.img_size = tuple(img_size)
        w, h = float(self.img_size[0]), float(self.img_size[1])
        self._norm4 = torch.tensor([w, h, w, h], dtype=torch.float32, device=self.device)
        self._norm8 = torch.tensor([w, w, h, h, w, w, h, h], dtype=torch.float32, device=self.device)
        self._denorm8 = torch.tensor([w, h, w, h, w, h, w, h], dtype=torch.float32, device=self.device)

    def _obs_to_model(self, obs):
        """[n, 4] pixels -> [n, 4, 1] normalised, mirroring BaseKNet.preprocess."""
        return (torch.as_tensor(obs, dtype=torch.float32, device=self.device) / self._norm4).unsqueeze(-1)

    def _cvstate_to_model(self, cv_state):
        """[n, 8] CV order -> [n, 8, 1] model layout, mirroring BaseKNet.x2state."""
        return (cv_state[:, _CV_TO_MODEL] / self._norm8).unsqueeze(-1)

    def _model_to_cvstate(self, model_state):
        """[n, 8, 1] model layout -> [n, 8] CV order, mirroring BaseKNet.postprocess."""
        flat = model_state.reshape(model_state.shape[0], 8)
        return flat[:, _CV_TO_XYWH] * self._denorm8

    # ------------------------------------------------------- dense bank plumbing
    def _adopt(self, attr_single):
        """Create the dense bank from the first per-track attribute dict."""
        for key, t in attr_single.items():
            axis = _batch_axis(key)
            if _is_time_padded(key, axis):
                t = _left_replicate_pad(t, _BUFFER_CAP)
            shape = list(t.shape)
            shape[axis] = self.capacity
            self.dense[key] = t.expand(*shape).clone()

    def _gather(self, idx, n):
        out = {}
        for key, t in self.dense.items():
            v = t.index_select(_batch_axis(key), idx)
            out[key] = v
        return out

    def _scatter(self, idx, batched):
        for key, v in batched.items():
            axis = _batch_axis(key)
            if _is_time_padded(key, axis) and v.shape[-1] > _BUFFER_CAP:
                v = v[..., -_BUFFER_CAP:]
            self.dense[key].index_copy_(axis, idx, v)

    # ------------------------------------------------------------------- phases
    def _true_len(self, attr):
        for key, t in attr.items():
            if _is_time_padded(key, _batch_axis(key)):
                return t.shape[-1]
        return _BUFFER_CAP

    def _adopt_slot(self, slot, attr):
        idx = torch.tensor([slot], device=self.device)
        if not self.dense:
            self._adopt(attr)
        clean = {}
        for key, v in attr.items():
            axis = _batch_axis(key)
            if v.shape[axis] != 1 and key in self.dense:
                # init_beliefs leaves some keys (e.g. SKNet's h_jac) holding the
                # previous batch's row count. Those are either batch-invariant or
                # recomputed every step, so any pooled row is a valid template.
                v = self.dense[key].narrow(axis, 0, 1).clone()
            elif v.shape[axis] != 1:
                v = v.narrow(axis, 0, 1)
            if _is_time_padded(key, axis):
                v = _left_replicate_pad(v, _BUFFER_CAP)
            clean[key] = v
        self._scatter(idx, clean)
        return idx

    def initialize(self, slot, obs_row):
        """init_beliefs for one new track; a handful per frame, not batched."""
        model = self.model
        with torch.no_grad():
            obs = self._obs_to_model(np.asarray(obs_row, dtype=np.float32).reshape(1, 4))
            self._grow(slot)
            model.batch_size = 1
            model.init_beliefs(obs)
            attr = dict(model._get_attribute())
            if self._true_len(attr) < self._window:
                self._young[slot] = attr
            else:
                self._adopt_slot(slot, attr)
            self._write_back(torch.tensor([slot], device=self.device), [slot], model.state)
        self.stats['inits'] += 1

    def _step_young(self, slot, is_predict, activated=None, obs_row=None):
        """Advance one not-yet-matured slot alone, exactly as BaseKNet does."""
        attr = self._young[slot]
        model = self.model
        model.batch_size = 1
        self.model._put_attribute(attr)
        if is_predict:
            state = attr['state'].clone()
            if not activated:
                state[:, -1, 0] = 0.0
                state[:, -3, 0] = 0.0
            model.filter_predict_step(state)
        else:
            model.state = self._cvstate_to_model(self.kf_gpu[[slot]])
            model.filter_update_step(self._obs_to_model(obs_row))
        self._young[slot] = dict(self.model._get_attribute())
        if self._true_len(self._young[slot]) >= self._window:
            self._adopt_slot(slot, self._young.pop(slot))
        self.stats['young_steps'] += 1
        return model.state

    def enqueue_predict(self, slot, activated):
        if self._pending_update:
            self._run_updates()
        self._pending_predict.append((slot, bool(activated)))
        self._pending_slots.add(slot)

    def enqueue_update(self, slot, obs_row):
        self._pending_update.append((slot, np.asarray(obs_row, dtype=np.float32).reshape(1, 4)))
        self._pending_slots.add(slot)

    def is_pending(self, slot):
        return slot in self._pending_slots

    def flush(self):
        if self._pending_predict:
            self._run_predicts()
        if self._pending_update:
            self._run_updates()

    def _run_predicts(self):
        items, self._pending_predict = self._pending_predict, []
        if not items:
            return
        all_slots = [s for s, _ in items]
        self._pending_slots.difference_update(all_slots)
        young = [(s, a) for s, a in items if s in self._young]
        mature = [(s, a) for s, a in items if s not in self._young]
        slots = [s for s, _ in mature]
        with torch.no_grad():
            for s, a in young:
                st = self._step_young(s, True, activated=a)
                self._write_back(torch.tensor([s], device=self.device), [s], st)
            if not mature:
                self.stats['predict_batches'] += 1 if young else 0
                return
            idx = torch.as_tensor(slots, device=self.device)
            batched = self._gather(idx, len(slots))
            act = torch.as_tensor([1.0 if a else 0.0 for _, a in mature], dtype=torch.float32, device=self.device)
            state = batched['state'].clone()
            # BaseKNet zeroes the w/h velocities for not-yet-activated tracks.
            state[:, -1, 0] *= act
            state[:, -3, 0] *= act
            batched['state'] = state
            model = self.model
            model.batch_size = len(slots)
            self.model._put_attribute(batched)
            model.filter_predict_step(state)
            self._scatter(idx, dict(self.model._get_attribute()))
            self._write_back(idx, slots, model.state)
        self.stats['predict_batches'] += 1
        self.stats['rows_predict'] += len(slots)

    def _run_updates(self):
        items, self._pending_update = self._pending_update, []
        if not items:
            return
        all_slots = [s for s, _ in items]
        self._pending_slots.difference_update(all_slots)
        young = [(s, o) for s, o in items if s in self._young]
        mature = [(s, o) for s, o in items if s not in self._young]
        slots = [s for s, _ in mature]
        with torch.no_grad():
            for s, o in young:
                st = self._step_young(s, False, obs_row=o)
                self._write_back(torch.tensor([s], device=self.device), [s], st)
            if not mature:
                return
            obs = np.concatenate([o for _, o in mature], axis=0)
            idx = torch.as_tensor(slots, device=self.device)
            batched = self._gather(idx, len(slots))
            model = self.model
            model.batch_size = len(slots)
            self.model._put_attribute(batched)
            # BaseKNet re-derives the model state from kf.x rather than reusing
            # the tensor left by predict, so mirror that here.
            model.state = self._cvstate_to_model(self.kf_gpu.index_select(0, idx))
            model.filter_update_step(self._obs_to_model(obs))
            self._scatter(idx, dict(self.model._get_attribute()))
            self._write_back(idx, slots, model.state)
        self.stats['update_batches'] += 1

    def _write_back(self, idx, slots, model_state):
        cv = self._model_to_cvstate(model_state).to(torch.float32)
        self.kf_gpu.index_copy_(0, idx, cv)
        self.kf_np[slots] = cv.cpu().numpy()

    def set_state(self, slot, value):
        """Supports CMC writing a fused state back into one track."""
        value = np.asarray(value, dtype=np.float32).reshape(8)
        self.kf_np[slot] = value
        idx = torch.tensor([slot], device=self.device)
        self.kf_gpu.index_copy_(0, idx, torch.as_tensor(value, dtype=torch.float32, device=self.device).view(1, 8))
        if 'state' in self.dense:
            self.dense['state'].index_copy_(0, idx, self._cvstate_to_model(self.kf_gpu.index_select(0, idx)))


class BatchedKNet:
    """Per-tracklet handle, API compatible with :class:`BaseKNet`."""

    order_by_dim = False

    def __init__(self, motion_model, img_size, bank=None):
        self.bank = bank if bank is not None else _shared_bank(motion_model)
        self.model = self.bank.model
        self.img_size = img_size
        self.bank.configure_size(img_size)
        self.slot = None
        self.kf = None

    def _ensure_slot(self):
        if self.slot is None:
            self.slot = self.bank.claim()
            self.kf = _StateView(self.bank, self.slot)
        return self.slot

    def drop(self):
        if self.slot is not None:
            self.bank.release(self.slot)
            self.slot = None
            self.kf = None

    def initialize(self, observation):
        slot = self._ensure_slot()
        self.bank.initialize(slot, np.asarray(observation, dtype=np.float32)[:4])

    def predict(self, is_activated=True):
        if self.slot is None:
            return
        self.bank.enqueue_predict(self.slot, is_activated)

    def update(self, observation, **kwargs):
        if self.slot is None:
            return
        self.bank.enqueue_update(self.slot, np.asarray(observation, dtype=np.float32)[:4])

    def get_state(self):
        return self.kf.x


_BANKS = {}


def _shared_bank(motion_model):
    """One bank per filter instance; tracklets share it through the model object."""
    bank = _BANKS.get(id(motion_model))
    if bank is None or bank.model is not motion_model:
        bank = BatchedKNetBank(motion_model)
        _BANKS[id(motion_model)] = bank
    return bank
