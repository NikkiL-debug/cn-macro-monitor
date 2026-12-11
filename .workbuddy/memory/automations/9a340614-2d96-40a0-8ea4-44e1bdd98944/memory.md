# 自动化执行记录：抽查 2026-12-10 21:40 全量快照（两融 / 涨跌停）

## 2026-12-11 10:24 执行

**结论：12-10 21:40 那档 Actions 根本没有触发，12-10 收盘数据从未落盘。只读核对，未改任何文件（工作区 git status 干净）。**

- 同步：15236/59948 两个代理均不通（连接被拒），清空代理变量后直连 fetch 成功；本地 HEAD == origin/main (10d7690)，无新提交。
- Actions：共 9 次 run，最近 #9 created 12-10 12:04、结束 12:14。之后零 run；12-11 08:45 档到 10:24 也未出现。workflow state=active，cron 40 13 / 45 0 已在 12-10 16:24 提交。判定：GitHub 定时器未派发（已知免费 cron 延迟/丢弃），非代码 bug。
- 快照：`cache/snap_20261210.json` 不存在。曾有一份（run #8/#9 于 12-10 09:42、12:14 提交），`fetched_at=12-10 12:05:07` 落在盘中，limits 记 20261210 / zt=57 / dt=1 / stale_days=0 而 breadth.as_of=12-09 → 盘中未完成数；该文件在 e84357e 重构（按数据日命名）中被删除，c35c7d8 回补出正确的 snap_20261209.json。**12-10 收盘真值至今缺失。**
- 两融：margin.csv 末行 12-09（rzye 2.1973万亿 / rzjme +18.73亿 / rzyezb 2.4906% / rzmre 1357.4亿，量级正常）；rz5 = -50.2 亿 → 绿；rzyezb 远低于 warn 2.62。无 margin_refreshed_at。
- 涨跌停：12-09 为 53/7（stale_days=1），12-08 为 108/4，与代码 docstring 实测一致。
- 一致性：margin / idx_hs300 / idx_zz1000 / idx_all_a 全部止于 12-09，四者互相同日但都无 12-10 → 整轮未跑，非单源掉队。
- 判级：state_hist 末条 2026-12-09；leverage/valuation/trend 全 green；最近跃迁 12-08 黄→绿（leverage+trend），held=2。
- 机制隐患（已记录，未修）：`resolve_limit_date` 仅对「09:30 之前」做归位，全量模式若被延迟到盘中跑，limits 会带当日盘中数且 stale_days=0。data_asof 改用指数 as-of 只解决了命名错位，未拦 limits 污染。
- 建议（等用户确认）：workflow_dispatch 或本地 `--ensure-last` 回补 12-10；长期给全量模式加盘中降级/日期归位。
