"""Neural motion model wrapper around a Kalman-style constant-velocity state.

``BaseKNet`` adapts a learned filter (``filternet`` KNet / VSMMoDEPKNet) to the
tracker's constant-velocity state interface ``[x, x', y, y', w, w', h, h']``.

Implementation notes (optimized):

- normalization vectors cached in ``__init__`` on the model device (no per-call
  ``.to()`` / host-device transfers)
- ``torch.as_tensor`` instead of ``torch.tensor`` (zero-copy for float32 numpy)
- duplicated "sync kf.x / model_attr" logic extracted into ``_sync_state``
- magic index lists hoisted to class constants
- ``postprocess`` keeps indexing/scaling on the model device and only moves the
  final result to CPU
- model forward methods (``initialize``/``predict``/``update``/``_sync_state``)
  run under ``torch.no_grad()``
"""
import numpy as np
import torch


class KF:
    """State container kept for API compatibility with the Kalman-based motion
    models.

    The actual filtering is done by the neural motion model, so only ``x`` (the CV state ``[x, x', y, y', w, w', h,
    h']``) is consumed downstream.
    """

    def __init__(self, ):
        self.x = None
        self.P = np.zeros((8, 8), dtype=np.float32)


class BaseKNet:
    order_by_dim = False

    # Reorder indices of the CV state [x, x', y, y', w, w', h, h'].
    _CV_TO_XYWH = [0, 2, 4, 6, 1, 3, 5, 7]  # [x, x', y, y', w, w', h, h'] -> [x, y, w, h, x', y', w', h']
    _CV_TO_MODEL = [0, 4, 1, 5, 2, 6, 3,
                    7]  # [x, y, w, h, x', y', w', h'] -> model state layout [x, x', y, y', w, w', h, h']

    def __init__(
        self,
        motion_model,
        img_size,
    ):

        self.model = motion_model
        self.device = next(self.model.parameters()).device

        self.kf = KF()

        self.img_size = img_size

        self.model_attr = dict()

        # Cache the normalization vectors instead of rebuilding them per call.
        width, height = float(img_size[0]), float(img_size[1])
        self._norm4 = torch.tensor([width, height, width, height], dtype=torch.float32, device=self.device)
        self._norm8 = torch.tensor([width, width, height, height, width, width, height, height],
                                   dtype=torch.float32,
                                   device=self.device)
        self._denorm8 = torch.tensor([width, height, width, height, width, height, width, height],
                                     dtype=torch.float32,
                                     device=self.device)

    def cv_state_to_xywh(self, x):
        """Select the x, y, w, h from the constant velocity state vector.

            [x, x', y, y', w, w', h, h']

        Args:
            x (torch.Tensor | np.ndarray): [x, x', y, y', w, w', h, h']

        Returns:
            _type_: [x, y, w, h, x', y', w', h']
        """
        return x[self._CV_TO_XYWH]

    def _norm_box(self, x):
        """Normalize a [x, y, w, h] box from pixels to [0, 1]."""
        return x / self._norm4

    def _denorm_box(self, x):
        """Denormalize an 8-dim state [x, y, w, h, x', y', w', h'] back to
        pixels."""
        return x * self._denorm8

    def preprocess(self, observation) -> torch.Tensor:
        """Normalize an observation [x, y, w, h] to [0, 1] and convert to model
        input.

        Args:
            observation (torch.Tensor | np.ndarray): box in pixels.

        Returns:
            torch.Tensor: [1, n, 1] in [0, 1], on the model device.
        """
        observation = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        observation = self._norm_box(observation)
        return observation.view(1, -1, 1).contiguous()

    def x2state(self) -> torch.Tensor:
        """KF state (pixels) -> model state [1, 8, 1] (normalized, model
        layout)."""
        x = torch.as_tensor(self.kf.x, dtype=torch.float32, device=self.device)
        x = x[self._CV_TO_MODEL] / self._norm8
        return x.view(1, -1, 1).contiguous()

    def postprocess(self, state: torch.Tensor) -> np.ndarray:
        """Model state [1, 8, 1] -> CV state [x, x', y, y', w, w', h, h'] in
        pixels.

        Indexing and scaling are done on the model device; only the final
        result is moved to CPU and converted to numpy.

        Returns:
            np.ndarray: CV state in pixels.
        """
        state = self.cv_state_to_xywh(state.flatten())
        state = self._denorm_box(state)
        return state.detach().cpu().numpy().copy()

    @torch.no_grad()
    def _sync_state(self):
        """Store the latest model output in ``kf.x`` and refresh the cached
        attributes."""
        self.kf.x = self.postprocess(self.model.state)
        self.model_attr = self.model._get_attribute()

    @torch.no_grad()
    def initialize(self, observation) -> None:
        """Initialize the learning-aided model with the first observation.

        Args:
            observation (torch.Tensor | np.ndarray): [x, y, w, h]
        """
        self.model.init_beliefs(self.preprocess(observation))
        self._sync_state()

    @torch.no_grad()
    def predict(self, is_activated=True):
        self.model._put_attribute(self.model_attr)

        if not is_activated:
            # if not activated, set the velocity of w and h to 0
            # [x, x', y, y', w, w', h, h']
            self.model.state[..., -1, 0] = 0.0
            self.model.state[..., -3, 0] = 0.0

        self.model.filter_predict_step(self.model.state)
        self._sync_state()

    @torch.no_grad()
    def update(self, observation, **kwargs):
        self.model._put_attribute(self.model_attr)
        self.model.state = self.x2state()
        self.model.filter_update_step(self.preprocess(observation))
        self._sync_state()

    def get_state(self, ):
        return self.kf.x
