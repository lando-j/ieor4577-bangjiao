# 最终 Demo 规划（12-13 起）

**截止：** 12 月 16 日（周三）23:59，纽约时间。
**形式：** 录视频提交，目标 10 分钟。用户自己把 .pptx 上传到 Google Drive，转成 Google Slides 后录制，再发邮件附上 Drive 链接。链接要设成"知道链接的人可查看"。
**要求：** 5–15 分钟，"Go through all your work"。
**定位：** 讲完整个学期的工作。
Kenneth 一直没有回复，所以 Demo 不依赖现场评分。

> 给新会话：先读本文件，再读 LOG.md（第 1–33 行）、RESULTS.md、results_summary.csv、PLAN_1202.md。
> 用户偏好：回复用中文，幻灯片和讲稿用英文。每一步开始前先说明意义和计划，经用户确认再做。
> 仓库是公开的，不要提交 REPORT_*.txt、PROPOSAL_EMAIL.txt 和 colab_run.ipynb。Python 用 experiments/venv/bin/python。

## 1. 形式与风格（照参考稿）

参考稿：`references/papers/Week2/Two_Tower_Paper_Complete_Parts_1_to_10  -  Repaired.pptx`，共 29 页。

- **页面**：16:9，13.33 × 7.5 英寸，白底。
- **字体**：衬线体（Times 风格）。
- **每页结构**：
  - 左上是灰色小字的段落标签，比如 "PART 1   WHY …"，12pt，颜色 617184。
  - 下面是一句话标题，就是这页的论点，约 32pt，深蓝 172B42，句末不加句号。
  - 左侧约 60% 宽放一张图。图下有一行灰色小字说明，约 13pt。
  - x≈8.5 英寸处有一条很淡的竖线（E6EBF0）。
  - 右侧放两三句短陈述，约 21pt：第一句深色写结论，后面灰色写补充。
  - 页脚左边写出处（比如 "LOG 24 · dev, 10k users"），右边写页码，用"段落.序号"的形式，比如 2.3。
  - 强调色：蓝 2468C9、绿 008678、橙 B76823。
- **讲稿**：每页都写在备注里。
- **交付**：
  - Google Drive 连接器没授权，所以先生成 .pptx，再由用户上传到 Google Drive，在 Google Slides 里打开（会自动转换）。也可以先授权连接器，由我直接上传。
  - 用 pptxgenjs 生成，图用 matplotlib 画，风格和幻灯片一致。
  - 本机没有 LibreOffice，做视觉检查前要先装：`brew install --cask libreoffice`。

## 2. 故事线（17 页 × 约 35 秒 ≈ 10 分钟，录视频）

主线：从第一天的热门度基线 0.147 讲起。先把评估做严，再一步步做到 0.3891，热门度基线的 2.6 倍，比 EASE 高 0.034。没成功的尝试和评估上的教训也作为结果来讲。

| 页 | 段落 | 论点（标题） | 左侧的图 | 来源 |
|---|---|---|---|---|
| 0.1 | 封面 | From 0.147 to 0.389: full-catalog movie recommendation | 完整的结果阶梯缩略图 | results_summary |
| 1.1 | 1 起点 | Rank all 20,720 movies; score the hidden 20% | 一个用户：80% 历史 → 前 20 → 命中的留出电影 | README |
| 1.2 | 1 起点 | Day one: popularity 0.147 → Item-KNN 0.257 → EASE 0.355 | 前三级阶梯 | LOG 0–2 |
| 1.3 | 1 起点 | Models over-recommend popular movies, but those slots hit most often | 各热门档：推荐位占比 vs 真实留出占比，加每档命中率 | popularity_report §1–2, LOG 4/11/12 |
| 1.4 | 1 起点 | The 0.04 gap to the paper was the metric, not the model | 同一预测下课程口径和论文口径的对比 | LOG 9 |
| 1.5 | 1 评估 | From then on: choose on validation users, score dev once, report a CI | 流程图 | LOG 13–14 |
| 2.1 | 2 神经模型 | Mult-VAE only beat EASE once the annealing was fixed | 退火快和退火慢两条验证曲线，0.3575 → 0.3626 | LOG 8/16 |
| 2.2 | 2 神经模型 | RecVAE: 0.3784, +0.023 over EASE | 阶梯延续，带置信区间 | LOG 18 |
| 2.3 | 2 神经模型 | RecVAE wins on short histories, EASE on long ones, so blend them | 按历史长度分组：RecVAE − EASE，带置信区间 | breakdown_report, LOG 19/20 |
| 2.4 | 2 神经模型 | Three seeds averaged: 0.3864; more seeds add nothing | 种子数与成绩的曲线（1/3/5 个） | LOG 22/25/33 |
| 3.1 | 3 重排序 | Retrieve 100 candidates, then learn to rank them | 候选数与候选召回的曲线（55% 在前 100 里，dev 上完美重排可达 0.67） | **新算** |
| 3.2 | 3 重排序 | LightGBM reranker: 0.3891, +0.034 over EASE, every user group better | 按历史分组的提升，带置信区间 | LOG 24, **导出** |
| 4.1 | 4 没成功的 | Seven more ideas, all flat on validation | 森林图：各尝试的增量和置信区间，围绕 0 | LOG 26–33 |
| 4.2 | 4 没成功的 | Even a genuinely different model adds nothing | iALS/RP3beta 的相关系数和增量；结论是重排序器受限于 5k 训练用户 | LOG 32 |
| 5.1 | 5 评估教训 | Picking the best epoch on validation flatters itself | 种子 4 每轮的验证曲线加快照；dev 上结果反过来 | 种子 4 日志, LOG 31/33 |
| 5.2 | 5 评估教训 | On users the models never saw, the gain holds: +0.032 vs +0.034 on dev | dev（见过的用户）和验证集（没见过的用户）上的成绩，和 EASE 对比 | **新算** |
| 6.1 | 6 总结 | The full ladder, and what I'd try next | 完整阶梯（10 个里程碑，两种口径）加三条下一步 | results_summary |

如果录出来超过 10 分钟，优先压缩 1.4、2.1 和 4.2。

## 3. 需要新算的数据（只读已有分数，不重新训练）

1. **候选召回曲线**（对应 4.2）：融合前 K 个候选（K = 20…500）里留出电影的占比，以及完美重排的上限。数据在 rerank_feats_dev.npz 和 dev 分数文件里。
2. **没见过的用户上的诚实估计**（对应 6.2）：
   - 在 5k 验证用户上比较：EASE λ=300（在 Xfit 上重新拟合）、融合、三种子融合、重排序器的 out-of-fold 结果（0.3670）。
   - 给出相对 EASE 的增量和置信区间，再和 dev 上的 +0.034 对比。
   - 这就是周报 next steps 第 2 条，也是 Demo 里"评估质量"最有力的一页。
3. **按历史长度分组的提升**（对应 4.4）：复用 exp_rerank 里的分组代码，导出成 CSV。
4. **种子 4 每轮的验证曲线**（对应 6.1）：直接从 Colab 日志里取，日志已经贴在对话里了，存成 runs/recvae_s4_curve.csv。
5. **森林图的数据**（对应 5.1）：从 LOG 第 26–33 行整理成 CSV。

## 4. 时间表

| 日期 | 内容 |
|---|---|
| 12-13（今天） | 确认规划 → 算第 3 节的数据 → 画所有图（figures/demo/） |
| 12-14 | 生成幻灯片和讲稿 → 视觉检查 → 交给用户看第一版 |
| 12-15 | 按反馈修改；用户排练，看实际时长 |
| 12-16 | 留作缓冲；用户上传到 Google Slides，录制或提交 |

## 5. 已确认（12-13）

1. 录视频提交。
2. 按 10 分钟准备。
3. 基线之前的内容也要讲：起点是热门度的 0.147，EASE 只是早期就做出来的一个基线。
4. 用户自己上传 .pptx，并用邮件发送 Drive 链接。

## 6. 进度

- 12-13 完成：
  - demo_data.py 生成 runs/demo_cold.csv、demo_candidates.csv、demo_groups.csv。
  - 手工整理了 runs/demo_forest.csv。
  - make_demo_figs.py 生成 figures/demo/ 下 14 张图，已逐张检查过重叠。
- 关键新数字：
  - 在没见过的用户（5k 验证用户）上，相对 EASE 的提升：RecVAE +0.022 [+0.017, +0.027]，重排序器 +0.032 [+0.028, +0.036]。
  - 对应的 dev 数字是 +0.023 和 +0.034。所以提升基本保住了，只低约 0.002。
  - 注意两组用户的绝对水平不能直接比（EASE 在验证集上 0.335，dev 上 0.355），只比增量。
  - 重排序器的验证数字来自 5 折 out-of-fold，而轮数也是在同一折上早停选的，略微偏乐观。
- 下一步：用 pptxgenjs 生成幻灯片和讲稿。图表用图片放进去，示意图用原生形状画。
- 12-13 第一版幻灯片：demo/build_deck.js → demo/IEOR4577_final_demo.pptx（17 页，validate 通过，LibreOffice 渲染后逐页检查过）。
  - 讲稿在每页备注里，共 1,260 词。按每分钟 145 词算约 8.7 分钟，加上停顿约 10 分钟。
  - 重新生成：`cd demo && NODE_PATH=$PWD/node_modules node build_deck.js`（先跑 ../make_demo_figs.py）。
