# 叠牌决策台

本地网页用来观察《羊了个羊：星球》牌面、比较走法、训练自博弈强化学习模型并控制自动出牌。支持 macOS 独立原生控制微信小游戏窗口（含前台等待与自动置顶切回），兼容标准 `983×1054` 及 Retina `2x` / 多分辨率缩放与裁剪窗口，覆盖绿色与蓝色主题，并保留 Codex `sky` 会话与离线截图复盘模式。

## 最新实测（2026 年 12 月 9 日）

本地深算录像中，最远一局从空卡槽开始，第 3 步首消，核对了 177 次点击、消除 57 组。最近结束的一局同样第 3 步首消，核对了 168 次点击、消除 54 组。两局都包含暂停后续跑，最终都在卡槽 6/7、亮牌无法三消时停止。这批录像尚无清盘记录。早期模拟对照及算法取舍见 [算法审计与复盘](docs/algorithm-audit.md)。

## 启动（Mac 独立模式，推荐）

需要 Node.js 20 或更新版本，以及 Python 3 环境（原生 macOS 窗口控制与纯 NumPy 强化学习模型均无需编译额外扩展或安装 PyTorch）。在解压目录运行：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
node dashboard.mjs .venv/bin/python 8830
```

在浏览器打开 [127.0.0.1:8830](http://127.0.0.1:8830/)。在 macOS 上直接启动 `dashboard.mjs` 时，会自动启用 **Mac 独立控制**（`macos-native`），无需开启 Codex 会话即可连接本机微信小游戏窗口；也可随时点击「导入截图」进行本地复盘（截图仅由本机控制台读取）。可选的第 3 个参数 `replayPath` 可在启动时预载一张本地截图。

### macOS 系统权限要求

首次在 macOS 上使用独立控制，需在「系统设置 → 隐私与安全性」中为运行控制台的终端或应用授权：

- **屏幕录制**：用于读取微信小游戏窗口标题并通过 `screencapture -x -o -l <windowId>` 仅截取目标窗口。
- **辅助功能**：用于通过 `NSRunningApplication` / `AXUIElement` 置顶目标小游戏窗口，以及通过 CoreGraphics `CGEvent` 发送原生左键点击。

### 控制台操作、自动切窗与安全暂停

- **检测微信窗口**：刷新本机「屏幕录制」「辅助功能」权限状态以及微信小游戏窗口是否打开、是否在前台，缺失权限或未找到窗口时显示中文排查指引。
- **读取微信（只读预览）**：只抓取并分析当前微信小游戏盘面，**不要求微信处于前台**（在浏览器点击即可直接读取）。
- **开始自动出牌（前台等待 + 自动切回）**：在浏览器点击「开始自动出牌」时，即使微信当前在后台，控制台也会先进入「等待切回」（`phase: waiting`）状态；若 **1.5 秒**内未手动切回，将自动激活微信并置顶「羊了个羊：星球」窗口，稳定确认前台后再开始读取、换算 Retina / 逻辑屏幕坐标并自动出牌（单轮默认上限 `maxMoves = 400` 步，等待期间可随时点击「暂停」取消）。
- **运行中切窗自动暂停与边界保护**：自动出牌已经开始后，若用户切到其他应用、切回微信主聊天窗口、目标窗口尺寸/ID 变化、或目标坐标越界，程序会立即拒绝点击并自动暂停，同时在状态栏展示中文停机原因、已核对步数与重算次数。
- **暂停**：随时中断等待或自动出牌，之后可基于微信当前盘面重新读取或继续。

## 自博弈强化学习与 5 类通用 3D 关卡评测

项目内置基于纯 NumPy 实现的置换不变策略-价值网络（v3，`GLOBAL_DIM=28`, `CAND_DIM=39`, `HIDDEN_DIM=80`）与通用 3D 关卡自博弈训练流水线（`game_env.py`、`ml_model.py`、`train_rl.py`、`model_weights.npz`），融合 `SheepSolver` 死局剪枝/残局精确回溯与 `DI-sheep` 槽位队列特征，可直接脱离实拍截图在 5 类高难随机 3D 关卡原型中自博弈强化并横向评测：

- **5 类通用 3D 关卡原型**（支持 `easy` / `medium` `57–90` 张 `10–15` 种 / `hard` `90–144` 张 `13–18` 种图案，含 6–10 列深达 12 层的竖向叠堆与约 35% 外露顶条）：
  1. `pyramid_blind`（金字塔 + 盲堆）：多层叠塔 + 侧边/底部盲牌堆
  2. `pillars_bridge`（高柱架桥）：高柱交错叠堆 + 桥接牌
  3. `crisscross_dense`（交叉密叠）：交错密集网格 + 多重遮挡
  4. `asymmetric_chaos`（非对称乱叠）：非对称任意 3D 有向无环图 + 侧盲堆
  5. `wechat_real_mirror`（微信真实镜像）：模拟微信《羊了个羊：星球》中心高叠柱 + 双侧盲堆 + 表面缓冲牌结构
- **纯 NumPy v3 策略-价值网络（`ml_model.py` + `model_weights.npz`）**：结合结构深度、`L1..L12` 深层暗牌与 `unknown_blockers`、`zero_next_legal` 危险信号、盲堆数量、卡槽不同图案数/对子/单张特征（`DI-sheep`）、高度均衡差（`level-top`）与模 3 守恒线索；训练时混入 25% `solvable=False` 难例随机洗牌盘面与紧卡槽负样本，使模型对绝境与可解局面具备更准的价值校准 `ml_win_prob`。
- **网页端训练与评测面板**：控制台底部提供**「自博弈强化训练与关卡评测」**面板，可查看当前加载的模型世代与 5 类关卡对比通关率，支持设置轮数/每轮局数并点击**「开始自博弈训练」**、**「运行关卡评测」**或**「停止训练」**。
- **命令行自博弈训练、对比评测与高难压力测试**：

```sh
# 在 5 类通用 3D 关卡上运行对比评测（纯贪心 vs 启发式 vs 自博弈 RL 模型）
.venv/bin/python train_rl.py --arena --episodes 80

# 运行高难可解 (hard_solvable) 与高难随机洗牌 (hard_random_shuffle) 双重压力评测
.venv/bin/python train_rl.py --stress --episodes 40 --json

# 增量自博弈强化训练（默认热启动现有 model_weights.npz，仅当新权重更优时晋级覆盖）
.venv/bin/python train_rl.py --iterations 4 --episodes 48 --json
```

如需从零重训或输出到新路径，可传 `--fresh` 或 `--out custom_weights.npz`。

## 顶栏视野扩展、L1–L12 深列暗牌、盲堆计数与混合求解

1. **多分辨率自适应、顶栏防裁切与嵌套组件去重**：对标准 `983×1054` 截图走零开销快速路径；对 Retina `2x`、`0.75x`/`0.8x`/`1.25x` 等比例缩放以及隐藏侧栏或标题栏高度变化的窗口自动定位画布并归一化。`BOARD = (465, 168, 930, 728)` 完整保留首行高位亮牌（如 `y ≈ 210` 的牌面），避免顶边裁切漏检；同时在牌区与卡槽连通域提取阶段对闭合亮色内芯（如毛线团/棉花团内部的白色闭合块）做面积降序嵌套去重（`_box_enclosed`），避免单张卡被重复计数或误报卡槽动画。
2. **全竖列 `L1..L12` 暗牌穿透与对称墨迹一致性**：
   - 每轮分析沿竖向叠柱向上扫描至第 12 层（`layer: 1..12`），**即使中间夹有尚未入库的未识别暗牌，也能继续识别其上方露出的深层已知花色**，并记录中间未识别挡牌数 `unknown_blockers`。网页画布会用分层配色动态渲染 `暗1`～`暗12` 标签与 `L4+` 提示汇总。
   - **对称墨迹一致性（`patch_ink`）**：`measure_patch()` 双向核对“原型墨迹覆盖观测图块”与“观测图块墨迹覆盖原型”，防止宽大亮色边角误匹配窄小图案。
3. **高精度盲堆条纹计数（`blind_piles`）**：向牌堆外侧扫描最远 `160px` 连续暗牌边缘条纹，校验垂直方差与 `5..13px` 稳定节距（遇到 `>15px` 整张明/暗牌面间隔立即终止，避免把中心深色牌堆误判为长盲堆），并在画布显示「盲堆×N」角标。
4. **混合求解器（`SheepSolver` 剪枝 + 3D DAG + 残局回溯 + 信念搜索）**：
   - **死槽不变量（`distinct_kinds < 6`）与下步零合法手截断（`_has_next_legal_continuation`）**：一旦落入 6 异类单张（或 `after_slots == 6` 且既无牌堆顶层、也无 `unknown_blockers == 0` 的直接 L1 子牌可消对），立即拦截自杀走法并将胜率估值钳制到 `0.0` / `<= 0.04`；同时防止半途丢弃卡槽已有花色、以及低占用时盲目消耗浅层留牌缓冲（Reserve-Buffer）。
   - **3D DAG 多步链式规划（`plan_chains`）**：最长 12 步、束宽 72 的束搜索严格基于 `unknown_blockers == 0` 的确定依赖链发现多组连消解锁路径（在画布上以编号圆点标注 `1, 2, 3...`）。
   - **残局精确回溯（`endgame_exact` / 「识别盘面可解」）**：当识别盘面没有盲堆或已知的未知挡牌，且已识别牌按实际槽位张数满足模 3 守恒（`<= 27` 张）时，通过哈希记忆化 DFS 求解该识别盘面的清盘路径；其余中盘局面由 `ml_model` v3 + 模 3 约束信念搜索（`ml_policy` / `belief_mcts` / `strategic_dig`）接管，并把 `unknown_blockers` 展开为随机中间阻挡节点参与推演。
5. **跨帧会话记忆（`--memory`）**：`autoplay.mjs` 在每次对局会创建会话级 `memory.json` 并通过 `--memory <file>` 传给 `vision.py`（结束后自动清理），跨步保留已见图案原型库与已消计数（模 3 奇偶辅助判断）；缺省该参数时保持无状态运行。
6. **评分含义**：盘面候选的百分比与「模型评分」分别反映短期模拟存活率与模型的相对评分。整局真实通关概率须另外校准；「保守值」取较少翻牌与较多翻牌两种设定中的较低值。完全被遮住且未露边缘的底层牌仍按概率分布推演，实际整局通关表现仍需结合真实微信对局持续校验。

## 自适应深算、跨局永久图鉴、CVaR 抗霉运保底与黑匣子录像

- **跨局图鉴（`atlas.py`）**：按绿、蓝主题持久化 48×48 色彩模板与 Sobel 梯度轮廓特征。GitHub 仓库从空图鉴启动，首次运行使用本局可见牌建立模板，实战时可增量学习并保存到本机的 `icon_atlas.npz`。可通过 `TILE_ATLAS_PATH` 使用已有的本地图鉴。
- **分级暗牌置信与在线压牌自校准（`vision.py` + `tracking.py`）**：结合像素边界入侵判定区分「铁证暗牌（`ironclad`）」与「线索级窄边暗牌（`probabilistic`）」——仅铁证暗牌可进入确定性连消链与残局精确回溯（已扩容至 `<= 45` 张 / `max_states=15000`），窄边暗牌以 Top-3 概率分布参与信念世界采样；每次点击验证后自动比对“预期翻亮 vs 实际翻亮”，发现漏判压牌立即在线写入 `occlusion_overrides` 修正遮挡图。
- **自适应不限时深思调度与 CVaR 信息集搜索（`long_search.py`）**：
  - **三档思考预算**：确定性好棋（残局精确解 / 立即消对 / 铁证解锁链）1～2 秒快速落子；常规步思考 4～8 秒（128 世界、32 步深）；卡槽 `>= 3` 或分水岭步自动拉满 12～25 秒（176～224 世界、42～48 步深 + 连续减半聚焦 Top 候选），Node 侧超时同步放宽至 60 秒。
  - **状态聚合信息集 + CVaR-25% 保底 + 削峰留缓冲**：用纯公共可观测状态摘要聚合 MCTS 树节点，防止未知翻牌分裂孤枝；废除短视的“1 组首消即停”截断；综合期望存活率与最差 25% 倒霉分支均值（`CVaR25`）决策，同时在槽位宽松时保护平铺浅层急救缓冲牌、优先削减最高叠柱与长盲堆。
- **默认纯无道具搏命到底 + 可选「绝境道具预警」**：默认绝不在 4/7 或 5/7 尚有非自杀活路时半途弃权；网页控制台提供「自适应深算」与「绝境道具预警」开关，开启预警后若重度深算确认常规存活率低于 8% 且卡槽留有救援余量，自动暂停提示先用洗牌/移出道具再无缝续玩。
- **20 局滚动实战黑匣子录像机与真实败局反哺（`flight_recorder.mjs` + `replay_arena.py`）**：自动保存最近 20 局每步原图、分析快照与活跃 `memory.json`，支持暂停断点无缝续玩、控制台一键回放/深算重跑，并可由 `train_rl.py` 自动提取真实高危败局参与 Hard-Mining 价值校准。

## 跨帧识别和自适应长程搜索

- GUI 自动出牌使用跨帧位置关联。每张亮牌有对局内的跟踪 ID，点击后在同一位置露出的牌会获得新 ID。半露牌保存跨帧的候选图案。在卡槽核对通过、亮牌翻出后，用新画面核对早先的暗牌线索，再计算下一步。
- 遇到卡槽占用较高或常规判断停住时，程序会用按观察分支的搜索，从较浅的推演扩大到最多 36 个模拟点击。采样局面在露出的牌一致时共享后续走法。模拟完全遮挡的牌仍依赖样本假设。GUI 的「长程评分」显示模拟评分、死槽比例、实际推演步数和采样次数。
- 可能填入第六格的候选需要有可见三消后续，或在假设盘面中获得足够的下一步支持。长程搜索没有支持时，旧策略的零分候选不会自动落下。
- 2026 年 12 月 8 日从空卡槽开始的一局，由程序独立选择并核对 9 次点击，其中自动恢复 4 次，最深推演 36 步。该局停在 6 格，未通关。此后修补了导致第 9 步的零分兜底，并验证了对应回归用例。修补后未重新开始整局。

## 开局首消与真实翻牌更新

- 从空卡槽启动时，程序先评估各候选到首消的步数、样本完成比例及腾槽空间。有亮牌直接组成的确定路线时优先采用。确认第一次三消后切回整盘搜索。
- 点击前为选中的牌记录各样本预测会露出的图案。卡槽核对通过后，跟踪器将新亮牌与原位置的图案冲突分别处理。普通翻牌偏差会降低样本权重。若盲堆紧邻翻出的牌与全部样本冲突，则重采样该盲堆并保留其余盲堆的条件分布。
- 按截图识别的条纹数量建立盲堆。图案余数无法放入当前推测的几何结构时，仪表盘显示「未定位牌」，这些样本只提供暂定的前瞻评分。整盘模拟没有可执行候选时，程序按观察分支重算下一组三消，仍检查填入第六格后的可操作性。
- 实战记录显示首消步数、已消除组数和翻牌前后的假设留存数量。预测中的样本比例用于比较候选，实际首消与通关结果以微信画面和卡槽核对为准。

2026 年 12 月 8 日，上一版在微信从空卡槽自动出牌 8 次，在第 4 次完成首消，累计消除 1 组，最后停在卡槽 5/7。程序进行了 5 次主动重算，没有接受人工走法。该局未通关。此版使用实局存档截图和本地回归用例验证。

## Codex `sky` 兼容模式

仍完全兼容通过 Codex Computer Use 传入外部 `sky` 对象（此时网页控制模式徽标显示为「Codex 连接」，并沿用队列与 `runLiveWorker()` 接手机制）。若 8830 端口已被占用，可改用 8831：

```js
const { sky } = await import('@oai/sky');
const { startDashboard } = await import('file:///解压目录/dashboard.mjs');
const dashboard = await startDashboard(sky, {
  python: '/解压目录/.venv/bin/python',
  port: 8830,
});
nodeRepl.write(dashboard.url);
```

点击「读取微信」或「开始自动出牌」后，在同一个 Codex 脚本会话中运行：

```js
nodeRepl.write(await dashboard.runLiveWorker());
```

在非 macOS 系统或传入 `{ nativeControl: false }` 且未传入 `sky` 时，控制台进入「离线复盘」模式，仍支持导入本地截图分析与自博弈评测。

## 测试

在解压目录运行全部三组自动化测试：

```sh
.venv/bin/python -m unittest -v
node --test test-macos-control.mjs
TILE_PYTHON=.venv/bin/python node --test test-autoplay.mjs test-flight-recorder.mjs
.venv/bin/python replay_arena.py
```

实拍相关测试会查找仓库父目录中的样本，有额外测试样本时可通过 `TILE_EXTRA_FIXTURE_DIR` 指定。实拍截图、运行录像和图鉴缓存保存在本机。

---

# English

## Tile Match Decision Lab

A local web app for inspecting the board in *Sheep a Sheep: Planet*, comparing moves, training a self-play reinforcement-learning model, and controlling automatic play. On macOS, it supports standalone native control of the WeChat mini-game window, including waiting for and automatically restoring the foreground window. It supports standard `983×1054` screenshots, Retina `2x`, other resolutions and scaled or cropped windows, both green and blue themes, Codex `sky` sessions, and offline screenshot review.

## Latest verified runs (December 9, 2026)

In the latest local deep-search recordings, the longest game started with an empty tray and made its first match on move 3; 177 clicks and 57 cleared sets were checked. The most recently completed game also made its first match on move 3; 168 clicks and 54 cleared sets were checked. Both games resumed after being paused and stopped with the tray at 6/7 when the visible tiles could no longer make a triple. Neither recording contains a board-clear. See [Algorithm Audit and Replay](docs/algorithm-audit.md) for earlier simulation comparisons and algorithm trade-offs.

## Getting started (recommended: standalone Mac mode)

Requires Node.js 20 or later and Python 3. Native macOS window control and the pure-NumPy reinforcement-learning model do not require compiling extra extensions or installing PyTorch. From the extracted directory, run:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
node dashboard.mjs .venv/bin/python 8830
```

Open [127.0.0.1:8830](http://127.0.0.1:8830/) in a browser. When `dashboard.mjs` is launched directly on macOS, **standalone Mac control** (`macos-native`) is enabled automatically. You can connect to the local WeChat mini-game window without starting a Codex session, or use **Import screenshot** at any time for local review (the screenshot is read only by the local dashboard). An optional third argument, `replayPath`, preloads a local screenshot at startup.

### macOS permissions

The first time standalone control is used on macOS, grant the terminal or app running the dashboard access in **System Settings → Privacy & Security**:

- **Screen Recording**: Reads the WeChat mini-game window title and captures only the target window with `screencapture -x -o -l <windowId>`.
- **Accessibility**: Brings the target mini-game window to the front using `NSRunningApplication` / `AXUIElement` and sends native left-clicks through CoreGraphics `CGEvent`.

### Dashboard controls, automatic window switching, and safe pause

- **Detect WeChat window**: Refreshes the local Screen Recording and Accessibility permission status and checks whether the WeChat mini-game window is open and in the foreground. If a permission is missing or the window cannot be found, the dashboard displays troubleshooting instructions in Chinese.
- **Read WeChat (read-only preview)**: Captures and analyzes only the current WeChat mini-game board. WeChat does **not** need to be in the foreground; click the control in the browser to read the board.
- **Start automatic play (wait for foreground + switch back automatically)**: When **Start automatic play** is clicked in the browser, the dashboard enters a `phase: waiting` state even if WeChat is in the background. If the user does not switch back within **1.5 seconds**, it activates WeChat and brings the *Sheep a Sheep: Planet* window to the front. After confirming that it is stably in the foreground, the dashboard reads the board, converts Retina/logical-screen coordinates, and plays automatically. The default per-run limit is `maxMoves = 400`; click **Pause** at any time while waiting to cancel.
- **Automatic pause and boundary protection when switching windows during a run**: Once automatic play has started, switching to another app, switching to the main WeChat chat window, changing the target window's size or ID, or moving the target coordinates out of bounds immediately rejects the click and pauses play. The status bar shows the reason for stopping, checked moves, and recalculation count in Chinese.
- **Pause**: Interrupts either the waiting state or automatic play at any time. The board can then be read again or play can be resumed from the current WeChat board.

## Self-play reinforcement learning and evaluation on five general-purpose 3D level types

The project includes a permutation-invariant policy-value network (v3) implemented in pure NumPy (`GLOBAL_DIM=28`, `CAND_DIM=39`, `HIDDEN_DIM=80`) and a self-play training pipeline for general-purpose 3D levels (`game_env.py`, `ml_model.py`, `train_rl.py`, `model_weights.npz`). It combines `SheepSolver` dead-end pruning and exact endgame backtracking with `DI-sheep` tray-queue features. It can train through self-play and compare performance on five types of challenging randomized 3D level prototypes without using real screenshots:

- **Five general-purpose 3D level prototypes** (supports `easy` / `medium`: `57–90` tiles and `10–15` kinds; `hard`: `90–144` tiles and `13–18` kinds. Levels include 6–10 columns, vertical stacks up to 12 layers deep, and approximately 35% exposed top strips):
  1. `pyramid_blind` (pyramid + blind piles): a multilayer stacked tower plus side/bottom blind piles.
  2. `pillars_bridge` (bridged tall pillars): interleaved tall stacks and bridging tiles.
  3. `crisscross_dense` (dense crisscross stacks): an interleaved dense grid with multiple layers of occlusion.
  4. `asymmetric_chaos` (asymmetric irregular stacks): an arbitrary asymmetric 3D directed acyclic graph plus side blind piles.
  5. `wechat_real_mirror` (WeChat real-board mirror): a simulated WeChat *Sheep a Sheep: Planet* structure with a high central stack, blind piles on both sides, and a surface buffer.
- **Pure-NumPy v3 policy-value network (`ml_model.py` + `model_weights.npz`)**: Uses structural depth, deep hidden layers `L1..L12` and `unknown_blockers`, danger signals `zero_next_legal`, the number of blind piles, tray features for distinct kinds/pairs/singletons (`DI-sheep`), height imbalance (`level-top`), and modulo-3 conservation clues. Training includes 25% hard shuffled boards labeled `solvable=False` and tight-tray negative examples, improving the model's value calibration `ml_win_prob` for both hopeless and solvable boards.
- **Web training and evaluation panel**: At the bottom of the dashboard, the **Self-play training and level evaluation** panel displays the currently loaded model generation and compares win rates across the five level types. Set the number of iterations and games per iteration, then click **Start self-play training**, **Run level evaluation**, or **Stop training**.
- **Command-line self-play training, comparative evaluation, and hard stress tests**:

```sh
# Compare greedy, heuristic, and self-play RL-model policies on the five general-purpose 3D levels
.venv/bin/python train_rl.py --arena --episodes 80

# Run paired stress evaluations on hard solvable and hard randomly shuffled boards
.venv/bin/python train_rl.py --stress --episodes 40 --json

# Incremental self-play training (warm-starts from model_weights.npz by default;
# promotes and overwrites it only when the new weights are better)
.venv/bin/python train_rl.py --iterations 4 --episodes 48 --json
```

Use `--fresh` to train from scratch or `--out custom_weights.npz` to write to a different path.

## Expanded top-of-board view, deep hidden columns L1–L12, blind-pile counts, and hybrid solver

1. **Adaptive multi-resolution handling, top-bar crop protection, and nested-component deduplication**: Standard `983×1054` screenshots use a zero-overhead fast path. For Retina `2x`, scales such as `0.75x` / `0.8x` / `1.25x`, and windows with hidden sidebars or varying title-bar height, the app locates and normalizes the canvas automatically. `BOARD = (465, 168, 930, 728)` preserves the full upper row of exposed bright tiles (for example, tiles around `y ≈ 210`) to avoid missing tiles cropped at the top. During connected-component extraction for the board and tray, nested-rectangle deduplication of enclosed bright cores (such as closed white regions inside yarn-ball/cotton-ball tiles) uses descending area order (`_box_enclosed`) to prevent duplicate tile counts and false tray-animation detections.
2. **Full-column `L1..L12` hidden-tile traversal and symmetric ink matching**:
   - Each analysis scans vertically up a stack through layer 12 (`layer: 1..12`). It can recognize a known tile exposed at a deeper layer even when an unidentified hidden tile between it and the top has not yet been added to the inventory, and records the count of such intermediate tiles as `unknown_blockers`. The web canvas dynamically renders color-coded `L1`–`L12` labels and an `L4+` summary.
   - **Symmetric ink consistency (`patch_ink`)**: `measure_patch()` checks coverage in both directions—whether prototype ink covers the observed patch and whether observed patch ink covers the prototype—so a broad bright corner is not mistaken for a narrow pattern.
3. **High-precision blind-pile stripe counting (`blind_piles`)**: Scans outward from the pile for dark tile-edge stripes over a maximum continuous distance of `160px`; validates vertical variance and a stable `5..13px` pitch; and stops immediately at a full light/dark tile-face gap of `>15px` to avoid mistaking a dark central stack for a long blind pile. The canvas displays a **Blind pile ×N** badge.
4. **Hybrid solver (`SheepSolver` pruning + 3D DAG + endgame backtracking + belief search)**:
   - **Dead-tray invariant (`distinct_kinds < 6`) and zero-legal-next-move cutoff (`_has_next_legal_continuation`)**: Immediately blocks a suicidal move and clamps the estimated win probability to `0.0` / `<= 0.04` when the tray reaches six distinct singletons, or when `after_slots == 6` with neither a top tile in a pile nor a directly matchable exposed L1 child with `unknown_blockers == 0`. It also prevents discarding a kind already in the tray partway through a run and avoids blindly consuming shallow reserve tiles when tray occupancy is low (Reserve-Buffer).
   - **Multi-step 3D DAG chain planning (`plan_chains`)**: Beam search with a maximum depth of 12 and width 72 discovers multiple chained-match paths that unlock tiles, relying strictly on known dependencies with `unknown_blockers == 0`. Numbered dots (`1, 2, 3...`) mark the paths on the canvas.
   - **Exact endgame backtracking (`endgame_exact` / “Board solvability”)**: When the recognized board has no blind piles or known unknown blockers, and the identified tile count satisfies modulo-3 conservation for the actual tray capacity (`<= 27` tiles), a hash-memoized DFS finds a board-clear path for that recognized board. Other mid-game boards are handled by `ml_model` v3 and modulo-3-constrained belief search (`ml_policy` / `belief_mcts` / `strategic_dig`), which expands `unknown_blockers` as random intermediate blocker nodes during simulation.
5. **Cross-frame session memory (`--memory`)**: For each game, `autoplay.mjs` creates a session-level `memory.json` and passes it to `vision.py` with `--memory <file>` (the file is cleaned up automatically at the end). Across moves it retains observed tile prototypes and cleared-tile counts to help infer modulo-3 parity. Without this argument, operation remains stateless.
6. **Meaning of scores**: Candidate-board percentages and **Model score** represent short-term simulated survival rate and the model's relative score, respectively. The real win probability for a full game requires separate calibration. **Conservative value** is the lower result from assumptions with fewer versus more tile reveals. Fully covered bottom-layer tiles whose edges are not visible are still simulated using probability distributions, so real full-game performance must continue to be validated against actual WeChat games.

## Adaptive deep search, persistent cross-game atlas, CVaR bad-luck protection, and black-box recordings

- **Cross-game atlas (`atlas.py`)**: Persists `48×48` color templates and Sobel-gradient contour features separately for green and blue themes. The GitHub repository starts with an empty atlas; on the first run, templates are built from tiles visible in that game. The atlas can learn incrementally during play and save locally to `icon_atlas.npz`. Set `TILE_ATLAS_PATH` to use an existing local atlas.
- **Graded hidden-tile confidence and online occlusion self-calibration (`vision.py` + `tracking.py`)**: Pixel-boundary intrusion tests distinguish **certain hidden tiles** (`ironclad`) from **clue-level narrow-edge tiles** (`probabilistic`). Only `ironclad` tiles are eligible for deterministic match chains and exact endgame backtracking (expanded to `<= 45` tiles / `max_states=15000`); narrow-edge tiles contribute Top-3 probability distributions to belief-world sampling. After each verified click, expected and actual reveals are compared. A missed occlusion detection is immediately written to `occlusion_overrides` to correct the occlusion map.
- **Adaptive unbounded deep-thinking schedule and CVaR information-set search (`long_search.py`)**:
  - **Three thinking budgets**: A proven good move (an exact endgame solution, an immediate match, or an `ironclad` unlock chain) takes 1–2 seconds. A normal move takes 4–8 seconds (128 worlds, depth 32). When the tray has `>= 3` tiles or the move is pivotal, the budget automatically expands to 12–25 seconds (176–224 worlds, depth 42–48, plus successive halving to focus on the top candidates). The Node-side timeout is extended in sync to 60 seconds.
  - **Aggregated information-set states + CVaR-25% floor + reserve protection**: MCTS nodes are aggregated by a summary of publicly observable state to prevent unknown reveals from splitting the tree into isolated branches. The shortsighted “stop after one first match” cutoff is removed. Decisions combine expected survival with the mean of the worst 25% of unlucky branches (`CVaR25`). When tray capacity allows, shallow exposed emergency-buffer tiles are preserved while the tallest stacks and longest blind piles are prioritized for reduction.
- **Default: use no power-ups and play to the end; optional “power-up warning in desperate situations”**: By default, the program never gives up partway through while a non-suicidal route remains at 4/7 or 5/7. The dashboard provides **Adaptive deep search** and **Power-up warning in desperate situations** switches. With the warning enabled, if deep search confirms a normal survival rate below 8% and the tray has rescue capacity left, the program pauses automatically and prompts the user to use a shuffle/remove power-up before seamlessly resuming.
- **20-game rolling flight recorder and real-loss feedback (`flight_recorder.mjs` + `replay_arena.py`)**: Automatically saves the original image, analysis snapshot, and active `memory.json` for each step of the most recent 20 games. Supports pause/resume from a checkpoint and one-click replay or deep-search reruns from the dashboard. `train_rl.py` can extract real high-risk losses for Hard-Mining value calibration.

## Cross-frame tracking and adaptive long-horizon search

- GUI automatic play associates tile positions across frames. Every bright tile receives a game-local tracking ID, and a tile revealed at the same position after a click receives a new ID. Partially revealed tiles retain candidate patterns across frames. After the tray is verified and a tile is revealed, the tracker checks earlier hidden-tile clues against the new frame before computing the next move.
- When tray occupancy is high or the normal decision process stalls, observation-branch search expands from shallower simulations to a maximum of 36 simulated clicks. Sampled boards share their continuation when revealed tiles agree. Simulated fully occluded tiles still depend on sample assumptions. The GUI’s **Long-horizon score** displays the simulation score, dead-tray ratio, actual search depth, and sample count.
- A candidate that could fill the sixth tray slot must have a visible follow-up match or sufficient support in the assumed boards. Without support from long-horizon search, a zero-score candidate from the old policy is no longer played automatically.
- In a game on December 8, 2026, starting with an empty tray, the program independently selected and verified 9 clicks, automatically recovered 4 times, and searched to a maximum depth of 36 moves. The game stopped with 6 tray slots occupied and was not won. A fallback that caused the ninth move was subsequently fixed and its regression test verified. The full game was not restarted after the fix.

## Opening matches and updating from actual reveals

- When starting with an empty tray, the program first evaluates each candidate by the number of moves to the first match, sample completion rate, and available tray space. A certain route formed by visible tiles is preferred. After the first triple is confirmed, the program switches back to full-board search.
- Before clicking, the program records the tiles each sample predicts will be revealed. After the tray is verified, the tracker handles newly bright tiles and pattern conflicts at their original positions separately. Deviations in ordinary reveals reduce the sample weights. If a tile revealed next to a blind pile conflicts with every sample, that blind pile is resampled while the conditional distributions for other blind piles are retained.
- Blind piles are initialized from the stripe count detected in the screenshot. If tile-pattern remainders cannot be placed into the currently inferred geometry, the dashboard displays **Unlocated tiles**; these samples provide provisional forward-looking scores only. If full-board simulation produces no executable candidate, the program recomputes the next triple by observation branches and still checks whether the sixth tray slot leaves an actionable move.
- Game records show the number of moves to the first match, sets cleared, and the number of retained reveal assumptions before and after each reveal. Sample proportions are used to compare candidates; actual first matches and wins are determined from the WeChat board and tray verification.

On December 8, 2026, the previous version played automatically from an empty tray for 8 clicks in WeChat, made its first match on the fourth click, cleared 1 set in total, and stopped with the tray at 5/7. The program recalculated proactively 5 times and did not accept any human moves. The game was not won. This version was validated using saved screenshots from a real game and local regression tests.

## Codex `sky` compatibility mode

The app remains fully compatible with an external `sky` object supplied through Codex Computer Use. In this mode, the dashboard's control-mode badge shows **Codex connected**, and it uses the existing queue and `runLiveWorker()` handoff mechanism. If port 8830 is occupied, use 8831 instead:

```js
const { sky } = await import('@oai/sky');
const { startDashboard } = await import('file:///解压目录/dashboard.mjs');
const dashboard = await startDashboard(sky, {
  python: '/解压目录/.venv/bin/python',
  port: 8830,
});
nodeRepl.write(dashboard.url);
```

After clicking **Read WeChat** or **Start automatic play**, run this in the same Codex script session:

```js
nodeRepl.write(await dashboard.runLiveWorker());
```

On non-macOS systems, or when `{ nativeControl: false }` is passed without a `sky` object, the dashboard enters **Offline review** mode. Importing and analyzing local screenshots and running self-play evaluation remain available.

## Tests

From the extracted directory, run all automated test commands:

```sh
.venv/bin/python -m unittest -v
node --test test-macos-control.mjs
TILE_PYTHON=.venv/bin/python node --test test-autoplay.mjs test-flight-recorder.mjs
.venv/bin/python replay_arena.py
```

Tests involving real screenshots look for samples in the repository's parent directory. Set `TILE_EXTRA_FIXTURE_DIR` to provide additional test samples. Real screenshots, run recordings, and atlas caches are stored locally.
