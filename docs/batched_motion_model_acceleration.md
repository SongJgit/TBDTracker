# 学习滤波器运动模型的批量化加速（BatchedKNetBank）

> 记录日期：2026-09-21 · 机器：3090 工作站（`Dell7920T`，conda env `tracking`）
> 相关代码：`tracker/trackers/motion_models/batched_knet.py`、`track.py`、`tools/test_batched_knet_equivalence.py`

---

## 1. 结论先行

在 DanceTrack val 单序列（`dancetrack0004`，1203 帧）+ ByteTrack + KNet 上：

| 运动模型实现 | FPS（CPU） | FPS（CUDA） | HOTA / DetA / AssA |
|---|---|---|---|
| 纯 KF（无网络，上限参照） | **489.25** | — | — |
| `knet` 逐条（原实现，基线） | 55.81 | 46.56 | 47.680 / 84.535 / 26.981 |
| `knet_batched`（本方案） | **140.33** | 80.51 | 47.680 / 84.535 / 26.981 |

**加速 2.51×，四组配置的跟踪指标逐位一致。** 模型侧（`filternet/models/`、`filternet/params/`）
**零改动**，模型的 `filter_predict_step` / `filter_update_step` 原样调用；唯一动到的
filternet 代码是加载器 `attempt_load_model`（见 §8）。

### 1.1 各权重的端到端复核（ByteTrack，同一序列，CPU）

| 运动模型 | 逐条 FPS | 批量化 FPS | 加速 | HOTA / DetA / AssA |
|---|---|---|---|---|
| KNet | 54.07 | 136.32 | 2.52× | 47.680 / 84.535 / 26.981 |
| SKNet | 59.50 | 129.83 | 2.18× | 63.853 / 84.176 / 48.497 |
| SIKNet | 30.08 | 84.80 | 2.82× | 49.635 / 84.548 / 29.219 |
| PKNet | 30.68 | 70.38 | 2.29× | 49.393 / 83.649 / 29.226 |
| PKNet (hd32) | 49.20 | 98.92 | 2.01× | 47.454 / 84.098 / 26.852 |
| ModePKNet (mem8) | 34.22 | 71.70 | 2.09× | 60.816 / 85.170 / 43.492 |
| ModePKNet (ghd32) | 31.89 | 66.07 | 2.07× | 49.185 / 84.534 / 28.702 |

七组权重的 HOTA / DetA / AssA / MOTA / IDF1 / IDSW 六项指标在逐条与批量化之间**逐项相同**，
加速比稳定落在 2.0–2.8×。

> **参考实现未被污染（实测）**：上表的逐条列是在 `h_jac` 收进 `_get_attribute` **之后**跑的，
> 其六项指标与该改动**之前**的运行逐项相同（KNet 47.680/84.535/26.981、SKNet
> 63.853/84.176/48.497、SIKNet 49.635/84.548/29.219、ModePKNet 60.816/85.170/43.492）。
> 这一条必须实测而不能推断——加键会改变 `BaseKNet` 的搬运内容，若 `h_jac` 并非恒定就会改变
> 数值。绝对 FPS 有 ~6% 的运行间抖动（ModePKNet 逐条两次为 32.29 与 34.22）。

> **报 FPS 时注意**：绝对值受机器负载影响明显（SIKNet 逐条在两次独立运行中分别为 49.4 与
> 30.1，差 1.6×），而**同一运行内**的逐条/批量比值稳定在 2.2–2.8×。论文里应报比值或
> best-of-N，不要单跑一次就报绝对 FPS。

开环等价测试（真实 ckpt，统一 **16 轨迹 × 40 帧**，seed=7），最大相对状态误差，判据 < 1e-5：

| 模型 | CUDA | CPU |
|---|---|---|
| KNet | 1.19e-07 | 1.21e-07 |
| SKNet | 6.28e-07 | 1.18e-07 |
| SIKNet | 4.83e-07 | 9.41e-08 |
| PKNet | 7.56e-07 | 1.13e-07 |
| PKNet (hd32) | 9.70e-08 | 1.21e-07 |
| ModePKNet (mem8) | 3.44e-06 | 1.18e-07 |
| ModePKNet (ghd32) | **1.16e-05 ⚠** | 4.38e-07 |

**14/14 全部收敛到 float32 精度底**，唯一超阈值的是 ModePKNet(ghd32) 的 CUDA 一格。

> **未收口的一项**：ModePKNet(ghd32) 在 CUDA 上给 1.161e-05，比 1e-5 判据高约 16%。同一权重
> CPU 侧是 4.38e-07，端到端六项指标仍逐项一致；偏差出现在 track 7 / frame 21 的单点。
> 结构性旁证：`ghd32` 与 `mem8` **网络结构完全相同**（§10 已逐项核对），二者 CUDA 误差分别
> 为 1.16e-05 与 3.44e-06，CPU 侧都干净——同一结构只在 CUDA 上、且随权重不同放大系数不同，
> 指向 MoDE gate 在阈值附近的浮点翻转被递归放大，而非池化路由错误。但这一条**尚未实测确认**，
> 因此该行记为"未收口"，不记为"通过"。

### 1.2 全量 DanceTrack val（25 序列 / 25,508 帧，ByteTrack，CPU，批量化）

脚本 `scripts/dancetrack/track_from_fold_byte_knet_batched_fullval.sh`（7 个权重严格串行，
每次一个进程），日志留在 `logs/fullval_batched/`，表格由 `tools/collect_fullval_fps.py` 汇总。
FPS 为**逐序列 FPS 在 25 个序列上的平均**（`track.py` 的 `average fps` 同一定义），
设备 CPU，均值密度 ≈9.3 条轨迹/帧（是 §1 那条稀疏序列的 2.3 倍）。

| 运动模型 | Params | 全量 val FPS | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
|---|---|---|---|---|---|---|---|---|
| KNet | 0.432 M | **85.88** | 58.470 | 80.868 | 42.430 | 92.494 | 59.776 | 1463 |
| SKNet | 1.532 M | 85.58 | 58.116 | 81.228 | 41.759 | 92.382 | 58.316 | 1539 |
| PKNet (hd32) | 0.212 M | 75.96 | 56.987 | 80.802 | 40.356 | 92.310 | 56.843 | 1590 |
| SIKNet | 1.478 M | 74.21 | 57.284 | 80.917 | 40.727 | 92.297 | 56.937 | 1642 |
| PKNet | 1.111 M | 72.62 | 58.835 | 80.668 | 43.083 | 92.380 | 59.605 | 1502 |
| ModePKNet (mem8) | 0.329 M | 54.70 | 57.064 | 81.464 | 40.143 | 92.325 | 56.381 | 1550 |
| ModePKNet (ghd32) | 0.329 M | 51.12 | 53.892 | 81.530 | 35.821 | 91.531 | 50.213 | 2338 |

密度敏感度：均值 FPS 从最高的 85.9 到最低的 51.1，但**单序列最差值**（KNet 43.5、ghd32 29.2）
都约为均值的 0.5–0.57 倍，即密集序列比稀疏序列慢 2 倍左右——批量化把每次调用的固定开销摊掉
之后，剩余成本才重新随轨迹数增长。

**全量数据上的等价证据（比 §4 的开环测试强一级）**：本表的 KNet 行与该权重的**历史逐条全量
结果** `results_tracked/dancetrack-val/bytetrack/fromdet-KNet-001-98496-WH` 对比，两份
`valid_detailed.csv` 共 26 个共有行 × 全部指标列 = **6877 个可比较单元格**，其中 HOTA / DetA /
AssA 的**全部 19 个 IoA 阈值 + AUC**、MOTA / IDF1 / IDSW **逐格完全相等**（0 处差异）。唯一的
差别是 `LocA_*` 有 ≤1e-7 的末位偏移，以及 `LocA(0)` 在旧文件里对部分序列记为 0（占位，非跟踪
差异）。这个组合是自洽的：LocA 是连续 IoU 的均值，末位即可见；而 HOTA 族由整数 TP/FP/FN 计数
构成，坐标末位级的差异不足以翻转任何阈值下的计数，因此逐格相等。

> 参数量与 FPS 在全量数据上仍然**不成单调关系**：0.212 M 的 PKNet(hd32) 比 1.111 M 的 PKNet
> 快 4.6%，而 0.329 M 的 ModePKNet 是全场最慢（详见 §9）。

---

## 2. 根因：成本全部在 update，而 update 是逐条 batch=1 的

KNet 的一个时间步分两半，但只有另一半跑网络：

```
filter_predict_step                     filter_update_step
┌──────────────────────────┐             ┌────────────────────────────────┐
│ get_pred_jac  F@state    │  解析式     │ step_KGain_est                 │
│ get_obs_jac   H@prior    │  （与 KF   │   ├ GRU_Q  h_Q ← …             │
│ 4 × torch.cat（buffer）  │   同构）    │   ├ GRU_P  h_P ← …             │
│ self.state = prior       │             │   └ GRU_S  h_S ← …  + 3×FC     │
└──────────────────────────┘             │ KGain_step → kalman_gain       │
   ↑ 无网络算子                          │ state = prior + K·innovation   │
                                         └────────────────────────────────┘
                                            ↑ GRU/FC 全在这里
```

证据：`filternet/models/hybrid_model/kalman_net/knet.py:622-634`（predict 只有雅可比与
`cat`）对比 `:636-672` + `KGain_step:469-541`（update 才调 `GRU_Q/P/S`）。SKNet 同构
（`split_knet.py:145-155` 对 `:179-182`）。

于是原实现每条轨迹每帧发起一次 **batch=1** 的前向：

```
frame t:  for tracklet in pool:        # ByteTrack 顺序，tracklet.predict() 逐条
              BaseKNet.predict() ──► _put_attribute(8个引用) ─► filter_predict_step
                                               └► postprocess → .cpu().numpy()   ← 阻塞 D2H
          associate()
          for (track, det) in matches:
              BaseKNet.update()  ──► _put_attribute ─► x2state (H2D) ─► filter_update_step
                                               └► postprocess → .cpu().numpy()   ← 阻塞 D2H
```

`_get_attribute` 返回的是**引用**（`knet.py:877-885`），那 8 次重绑定是纳秒级，**不是**瓶颈。
真正的开销是每条轨迹 2 次阻塞式 GPU↔CPU 同步 + 数十次小 kernel launch。实测
≈3.9 ms/轨迹/帧，网络合计 15.5 ms/帧 = 端到端跟踪时间的 **88%**。

---

## 3. 方案：稠密槽位池 + 延迟 flush

### 3.1 状态从模型里搬到外部池

```
   原：状态寄生在模型上，逐条换入换出            新：稠密池，一行一条轨迹
   ┌────────────┐  ← put/get ← track0            dense['state']        [cap, 8, 1]
   │  model     │  ← put/get ← track1            dense['state_post_buffer'] [cap, 8, 50]
   │  .state    │  ← put/get ← track2   ...      dense['obs_buffer']     [cap, 4, 50]
   │  .h_P/.h_S │                                 dense['h_P']       [1, cap, 64]
   └────────────┘                                        │  ▲
    N 次 batch=1 前向 + 2N 次 D2H                  index_select│  │index_copy_
                                                            ▼  │  每阶段各一次
                                                        1 次 batch=n 前向
```

关键点：模型暴露的每个逐轨迹张量都带 batch 轴（GRU 隐状态在 **dim 1**，其余在 dim 0），
所以把它们沿该轴 stack 起来就是一次合法的批前向。`model.batch_size` 在
`init_beliefs` 里由 `state.shape[0]` 赋值、步内只读，因此每次调用前覆写即可。

### 3.2 为什么"统一到 50 列"是保值的

各槽位历史长度天然不一致（新轨迹 3 列，老轨迹 50 列），无法直接 cat。解法是每个槽固定
50 列、新建时左侧 replicate 填充。这成立是因为**模型所有历史读取都是右对齐的**：

```
读取模式：  [..., -1]  [..., -2]  [..., -3]   ← KNet 差分
            [..., -memory_size:]              ← PKNet 窗口
            [..., -correction_seq_len:]        ← ModePKNet 门控
缓冲区：    | 旧 ────────────────────── 新 |
                                         ↑ 只有右端被读
```

左侧填什么都不影响被读到的值。PKNet 本身在 `patch_knet.py:211-222` 就对年龄 < `memory_size`
的轨迹做同样的左 replicate 填充，两者在此等价。

### 3.3 延迟 flush：真正的胜负手

批量化必须知道"一帧的批量边界"。边界天然存在——ByteTrack 是
`所有 predict → 关联(读 kf.x) → 部分 update`。所以让 `tracklet.motion_model.kf.x`
**首次被读时**才执行队列，就把 N 次前向折成 1 次，且不用改任何 tracker 代码。

但这里有个陷阱。`Tracklet.tlwh`（`tracklet.py:146-150`）**无条件**读
`motion_model.kf.x`：

```python
def xywh_to_tlwh(self):
    x = self.motion_model.kf.x      # ← 连"检测框伪轨迹"也会读
```

于是 `Tracklet.update()` 里的 `new_track.tlwh` 会触发 flush，把 update 队列冲成一条一批。
实测这一处就让批量化白做：

```
修复前  update_batches = 4467  ≈ tracks_created(4609)   → 53.04 fps（反而更慢）
修复后  update_batches = 1202  == 帧数                    → 140.33 fps
```

修法是 flush 只在**本槽自身有排队任务**时触发（`_StateView.x` → `bank.is_pending(slot)`）。
各槽状态互相独立，所以"这个槽没排队 → 缓存值就是最新的"成立。

---

## 4. 正确性如何验收：不要用 HOTA

批量化会改变 kernel 选择与归约顺序，FP 末位必然不同。而跟踪是**混沌**系统：一次关联
翻转就会让轨迹永久分叉。因此最终指标必然偏离基线，不能当验收判据。

用**开环等价测试**（`tools/test_batched_knet_equivalence.py`）：固定一条观测流与匹配决策
（不引入真实关联），把同一序列同时喂给 `BaseKNet`（逐条）与 `BatchedKNetBank`，逐步比较
CV 状态。判据必须是**相对**误差——状态各量级跨像素/速度/宽高，绝对阈值会被最大维度支配
（早期用绝对阈值时，随机权重下递归发散，偏差从 7.6e-6 涨到 40，误判为 bug）。

```
真实基线 ckpt（epoch=4-valAR=0.98496）· 24 轨迹 × 60 帧
device=cuda   max relative state diff = 1.146e-07   (abs 3.052e-05 px)   PASS
device=cpu    max relative state diff = 1.452e-07   (abs 3.052e-05 px)   PASS
```

偏差稳定在 float32 精度底且不随递归步数放大 → 状态路由正确。端到端 HOTA 一致是额外的
旁证，不是判据。

---

## 5. 收益随轨迹密度的关系（纯模型基准）

`--bench` 模式绕开 tracker，直接测运动模型 ms/帧（GPU，真实 ckpt）：

| 活跃轨迹数 | 逐条 ms/帧 | 批量化 ms/帧 | 加速 |
|---|---|---|---|
| 4 | 17.23 | 5.03 | 3.4× |
| 8 | 34.39 | 5.20 | 6.6× |
| 16 | 63.87 | 4.89 | 13.1× |
| 32 | 128.22 | 5.08 | 25.2× |
| 64 | 256.84 | 5.14 | 49.9× |
| 128 | 514.78 | 5.35 | 96.3× |
| 256 | 1060.38 | 6.36 | 166.8× |

逐条严格线性于 N，批量化近似常数（≈5 ms/帧）→ 完全摊薄。

```
ms/帧
1060 │                                                  ● 逐条(线性)
     │                                            ●
 515 │                                      ●
     │                                ●
 257 │                          ●
     │                    ●
 128 │              ●
     │        ●
  17 ●  ●                              ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  批量化(≈常数)
     └──4───8───16───32───64───128───256──► 轨迹数
```

**本次端到端 A/B 序列平均仅 4.01 条轨迹**，属 DanceTrack 稀疏场景，故只拿到 2.0–2.8×；全量
val 的密度是 9.3 条/帧（§1.2），但那一侧只测了批量化，**密集数据上的实测加速比仍未拿到**。

设备选择：在 N≈4 的密度下 CPU 反而优于 GPU（54→46 / 140→81），因为收益是"消除每次调用
的固定开销"，GPU 会再加 launch 与传输成本。密度上升后 GPU 才划算（批量化的绝对成本与 N
无关）。**报告 FPS 必须注明设备。**

---

## 6. 怎么用

```bash
# 基线（默认，保持历史数字可复现）
bash ./scripts/dancetrack/track_from_fold_byte_knet_testscripts.sh

# 批量化
MOTION_MODEL_TYPE=knet_batched bash ./scripts/dancetrack/track_from_fold_byte_knet_testscripts.sh

# 全量 DanceTrack val（25 序列），7 个权重严格串行，日志留在 logs/fullval_batched/
cd /data/Project/MOT_Methods/TBDTracker-dev
PY=/home/coco/miniforge3/envs/tracking/bin/python \
    bash ./scripts/dancetrack/track_from_fold_byte_knet_batched_fullval.sh
# 同一批权重的逐条对照（结果目录自动加 -knet 后缀，不覆盖批量化）
MOTION_MODEL_TYPE=knet PY=/home/coco/miniforge3/envs/tracking/bin/python \
    bash ./scripts/dancetrack/track_from_fold_byte_knet_batched_fullval.sh

# 汇总成表（平均 FPS + TrackEval 六项指标）
python tools/collect_fullval_fps.py
```

直接调 `track.py` 的两个开关：

| 参数 | 取值 | 说明 |
|---|---|---|
| `--motion_model_type` | `knet`（默认） / `knet_batched` | 逐条 / 批量化 |
| `--motion_model_device` | `cpu`（默认） / `cuda` | 学习滤波器所在设备 |

> 注意：`attempt_load_model` 用 `map_location='cpu'`，而 `track.py` 历史上从不
> `.to(device)`，所以**既有 knet 系 FPS 全部是 CPU 数字**；`--device` 只作用于检测器分支，
> `file` 模式下没有检测器。`--motion_model_device` 即为显式控制该行为而加。

运行结束会打印状态池统计，用于确认批量确实成形：

```
batched motion bank: frames=1202 tracks_created=4609 predict_batches=1202
                     update_batches=1202 mean_tracks_per_predict=4.01
```

`predict_batches` / `update_batches` 应当 ≈ 帧数；若接近 `tracks_created` 说明批又被冲散了。

---

## 7. 改动清单

| 文件 | 变更 |
|---|---|
| `tracker/trackers/motion_models/batched_knet.py` | 新增。`BatchedKNetBank` 稠密槽位池 + `BatchedKNet` 逐轨迹句柄（与 `BaseKNet` 同 API） |
| `tracker/trackers/tracklet.py` | 注册 `knet_batched`；dict 形式 motion 透传 `bank` |
| `track.py` | `--motion_model_type`、`--motion_model_device`、按序列新建状态池、状态池统计日志；dump 时以路径字符串替换不可序列化的 bank |
| `scripts/dancetrack/track_from_fold_byte_knet_testscripts.sh` | 两个环境变量开关；非默认模式的结果目录加后缀，避免覆盖 |
| `tools/test_batched_knet_equivalence.py` | 新增。开环等价测试 + `--bench` 纯模型基准 |
| `tools/collect_fullval_fps.py` | 新增。从 `logs/fullval_batched/*.log` + 各结果目录的 `abstract.txt` 汇总全量 val 表格 |
| `tools/model_params.py` | 新增。从 ckpt 统计可训练参数与模块明细（§9） |
| `scripts/dancetrack/track_from_fold_byte_knet_batched_fullval.sh` | 新增。全量 `dancetrack-val` + `DanceTrack` eval，7 个权重严格串行，逐序列 FPS 落盘 |
| filternet `utils/misc.py` | `attempt_load_model`：先按**类名**解析模型（ckpt 里存的是全模块路径，模块重命名后就查不到），子串启发式退居其次并改为"最具体优先" |
| filternet `split_knet.py` / `siknet.py` | `h_jac` 收进 `MOTSplitKalmanNet` / `MOTSemanticIndependentKalmanNet` 的 `_get_attribute`/`_put_attribute` |

设计上刻意保留 `knet` 老路径，使 A/B 可并列、论文可同时报"原实现"与"批量化"。

---

## 8. 尚未验证 / 已知边界

1. **模型覆盖**：KNet / SKNet / SIKNet / PKNet / ModePKNet 五类共七组权重均已复核（§1.1）。
   其中仅 ModePKNet(ghd32) 的 CUDA 开环值 1.16e-05 略过 1e-5 判据，记为**未收口**（见 §1.1 注）。
   PKNet 用的是新权重
   `runs/Dance_msl50_0.02_CXCYWH_test/PKNet_..._v0/checkpoints/epoch=4-valAR=0.93004.ckpt`。
   旧 `Dance_msl50_0.01_NBWH_CXCYWH/PKNet_..._v0` 的 ckpt 与当前 `PatchKalmanNet` 签名结构性
   不兼容（存的是 `max_memory / d_model / patch_size / patch_stride`），已弃用。
   RevIN 的逐样本统计量（`last/total_mean/total_stdev`）经核实**不构成隐患**：`mode='norm'`
   每次 forward 先算统计再归一化/反归一化，且统计沿 dim=2 逐样本归约，故批量调用内自洽。
2. **仅 1 条稀疏序列的逐条/批量化 A/B**（均值 4.01 条轨迹，§1.1）。全量 val（9.3 条/帧）目前
   只跑了批量化一侧（§1.2），因此**密集数据上的实测加速比仍未测**——按 §5 的密度曲线应显著
   高于 2.5×，但那是外推不是测量。要补只需
   `MOTION_MODEL_TYPE=knet` 重跑 `track_from_fold_byte_knet_batched_fullval.sh` 的 7 个权重。
3. **BotSORT 的 CMC 会写 `kf.x`**（`cmc.py:360`）。`BatchedKNetBank.set_state` 已实现但
   未实测；用 `--tracker botsort` 时应先看指标是否与基线一致。
4. `_BANKS` 全局按 `id(model)` 缓存。`track.py` 走的是"按序列显式新建 bank"，因此当前
   用法安全；但直接构造 `BatchedKNet(model, img_size)` 而不传 `bank` 时会跨序列复用池。
5. 状态池上限按 `capacity` 倍增扩张（`_grow` 会保留已有行），未做压缩，长序列上池只增不
   减；释放靠 `drop()`，而现有 tracker 不会调用它——单次序列内无影响，跨序列靠新建 bank。
6. **新增模型的判据**：凡是"predict 写、update 读"的逐轨迹张量，必须出现在该模型的
   `_get_attribute` 里。SKNet/SIKNet 的 `h_jac` 此前漏在外面，已收进
   `split_knet.py` / `siknet.py` 的 `_get_attribute`/`_put_attribute`；池侧不再维护任何模型
   专有名字名单。漏加会由开环等价测试暴露（形状冲突或数值偏离），不会静默通过。
7. `f_jac`（SKNet/SIKNet）与 `gate_weights`（ModePKNet）是**只写不读**的死存储，刻意未入池。
   若将来有代码开始读它们，需同样收进 `_get_attribute`。

---

## 9. 参数量与"参数不等于速度"

`tools/model_params.py`（在 TBDTracker 根目录运行）从 ckpt 重建模型后统计可训练参数：

| 运动模型 | 类 | Params | ckpt | 逐条 FPS（稀疏序列） | 全量 val FPS（批量化） |
|---|---|---|---|---|---|
| KF 基线 | —（解析式 CV 滤波） | 0 | — | 489 | — |
| PKNet (hd32) | `MOTPatchKalmanNet` | **0.212 M** | 2.6 MB | 49.2 | 75.96 |
| ModePKNet | `MOTVSMMoDEPatchKalmanNet` | 0.329 M | 3.99 MB | 32–34 | 51.1–54.7 |
| KNet(Arch2) | `MOTKalmanNetArch2` | 0.432 M | 5.22 MB | 54.0 | 85.88 |
| PKNet | `MOTPatchKalmanNet` | 1.111 M | 13.37 MB | 30.7 | 72.62 |
| SIKNet | `MOTSemanticIndependentKalmanNet` | 1.478 M | 17.79 MB | 30–49 | 74.21 |
| SKNet | `MOTSplitKalmanNet` | 1.532 M | 18.42 MB | 59.5 | 85.58 |

最后一列（§1.2）说明这个矛盾**不是稀疏序列的假象**：全量 val 上参数量最小的 PKNet(hd32) 排
第三，参数量最大的 SKNet 反而与 KNet 并列第一（85.58 vs 85.88），而参数只有 KNet 76% 的
ModePKNet 仍是最慢（51.1–54.7）。

**必须提醒的矛盾**：参数量与速度**两个方向都有反例**，因此不能互为推断——

- SKNet 参数是 KNet 的 3.5 倍（1.532 M vs 0.432 M），逐条 FPS 却更高（59.5 vs 54.0）；
- ModePKNet 参数比 KNet 少 24%（0.329 M vs 0.432 M），FPS 却最低（32–34）。

原因是端到端成本由"每次调用的固定开销 × 每步串行算子数"决定，而非 FLOPs/参数量：ModePKNet
在 PKNet 之上多串了 expert/gate 分支，还要额外维护 `correction_buffer`/`innovation_buffer`
两个历史窗口；而 PKNet(hd32) 与 PKNet 的差异正是同一结构下 `hidden_dim=32` 覆盖掉
`gru_scale_s` 推出的 256 维隐层，参数缩到 1/5、FPS 从 30.7 升到 49.2——**族内**参数量与速度
是同向的，**跨架构**则不是。所以论文里 Params 与 FPS 两列要分开解释。

各模型参数主要落在（`--top` 明细）：KNet `FC2` 361,632 / `GRU_P` 32,640；
SKNet·SIKNet 两个 `GRU` 各 693,120；PKNet `GRU1` 640,512 / `GRU2` 394,752；
ModePKNet `GRU1` 206,208 / `GRU2` 107,904。`state_dict` 元素数与可训练参数完全相等，说明
这些模型没有注册 buffer（`F`/`H` 是普通属性）。

## 10. 所用权重及其训练数据（溯源方法）

| 运动模型 | 权重实验 | 噪声档 | 数据族 |
|---|---|---|---|
| KNet / SKNet / SIKNet / ModePKNet(mem8) | `Dance_msl50_0.01_NBWH_CXCYWH` | 0.01 | `NoiseBaseCXCYWH_X1Y1WH` |
| PKNet | `Dance_msl50_0.02_CXCYWH_test` | 0.02 | `NoiseBaseCXCYWH_X1Y1WH` |
| PKNet (hd32) | `Dance_msl50_0.02_CXCYWH_test` | 0.02 | `NoiseBaseCXCYWH_X1Y1WH` |
| ModePKNet(ghd32) | `Dance_msl50_0.001_CXCYWH_test` | 0.001 | `NoiseBaseCXCYWH_X1Y1WH` |

数据族与结构**一律从 ckpt 内嵌的 `cfg` 读**，不依赖目录名：`_test` 两个实验因训练被中断而**没有
`configs/config.py`**（`tools/train.py` 只在 `trainer.fit` 返回后才 dump），此时 `torch.load(...)['cfg']`
里的 `DATA.*_dataset.ann_file` 与 `MODEL` 参数仍是权威的。

**结论**：五类模型（7 组权重）的训练数据族一致，但**噪声档不一致**（0.001 / 0.01 / 0.02）。效率表无影响
（FPS 只取决于网络结构与调用方式）；**精度表若横向比较必须注明各行的噪声档**，否则会得出
"某模型更差"的错误结论——ModePKNet 在 0.001 档 valAR 0.99880、PKNet 在 0.02 档 0.93004，
这类数字本就不可直接比。§1.2 的全量 val 精度列正踩在这个坑上：那里 HOTA 从 53.892 到 58.835
的跨度**不能**读成模型好坏排序，因为四行来自 0.01、两行来自 0.02、一行来自 0.001。

`ghd32` 变体经逐项核对与 `mem8` 基线**结构完全相同**（`hidden_dim=32`、`memory_size=8`、
`correction_seq_len=5`、`expert_hidden_dim=64`、`gate_hidden_dim=32`），参数量相等即由此而来，
二者仅训练数据档不同。

## 11. 下一步

单个权重到位后的三步（已全部执行过一遍）：

1. `tools/test_batched_knet_equivalence.py --ckpt <ckpt> --device {cpu,cuda}` 确认等价（相对误差 < 1e-5）；
2. `track.py --motion_model_type {knet,knet_batched}` 报 FPS 与六项指标；
3. `--bench` 出该模型的"ms/帧 vs 轨迹数"曲线。

仍然缺的四项，按对论文的影响排序：

1. **密集数据上的实测加速比**——全量 val 只跑了批量化一侧，`MOTION_MODEL_TYPE=knet` 重跑
   `track_from_fold_byte_knet_batched_fullval.sh` 即可补齐（约 1.5 小时）。
2. **精度表的噪声档对齐**——§1.2 的精度列跨行不可比（§10）。要么在同一噪声档重出一套权重，
   要么论文里精度表与效率表分行呈现并标注各自的权重来源。
3. **ModePKNet(ghd32) CUDA 开环 1.16e-05 收口**（§1.1 注）。
4. **BotSORT 的 CMC 写 `kf.x` 路径未实测**（§8 第 3 条）。
