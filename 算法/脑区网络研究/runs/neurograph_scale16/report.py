"""汇总实测文件并生成中文报告和四联图。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("四柱稠密", "十六柱择四", "十六柱稠密")
MODES = ("符号状态", "联想记忆", "图像分类", "物理时序")
COLORS = ("#627c99", "#07866c", "#b16539")
METRICS = {
    "A4-L32": ("符号 32 拍", True), "A4-L128": ("符号 128 拍", True),
    "MQAR-L128": ("联想 128 拍", True), "MQAR-L256": ("联想 256 拍", True),
    "CIFAR": ("图像前一名", True), "ETT-clean": ("时序干净均方误差", False),
    "ETT-stress": ("时序压力均方误差", False),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(directory, native_path):
    trials = [read(p) for p in sorted(directory.glob("arm*-seed*/result.json"))]
    seen = set()
    for row in trials:
        key = row["arm"], row["seed"]
        if key in seen or key[0] not in (0, 1, 2) or key[1] not in (0, 1, 2):
            raise ValueError("训练单元身份重复或超出对照协议")
        seen.add(key)
    common = ("rounds", "batches", "lengths", "datasets", "sources", "torch_version")
    if trials and any(any(r[k] != trials[0][k] for k in common) for r in trials):
        raise ValueError("记录的对照协议不一致")
    if trials and any(sha(HERE / name) != value for name, value in trials[0]["sources"].items()):
        raise ValueError("训练记录中的源码与交付源码不一致")
    groups = [[r for r in trials if r["arm"] == arm] for arm in range(3)]
    stat = {}
    for arm, rows in zip(ARMS, groups, strict=True):
        if rows:
            arm_metrics = {}
            for key, (label, accuracy) in METRICS.items():
                values = [r["task_metrics"][key]["value"] for r in rows]
                arm_metrics[key] = dict(指标=label, 单位="比例" if accuracy else "均方误差",
                                        种子=[r["seed"] for r in rows], 实测=values,
                                        均值=statistics.mean(values),
                                        样本标准差=statistics.stdev(values) if len(values) > 1 else None)
            stat[arm] = arm_metrics
    native = read(native_path) if native_path and native_path.is_file() else None
    artifacts = {}
    if native:
        if {r["arm"] for r in native["arms"]} != {0, 1, 2} or native["machine"] != "aarch64":
            raise ValueError("原生结果缺少三臂或原生架构不一致")
        artifacts = {p.name: sha(p) for p in sorted(native_path.parent.glob("arm*"))
                     if p.suffix in (".weights", ".tape")}
    return dict(状态="完成" if len(seen) == 9 and native else "待测",
                依据提交="129d1c83", 车端="RK3588 实板验收待完成",
                训练单元数=len(seen), 三臂统计=stat, 训练记录=trials, 原生测试=native,
                原生工件校验=artifacts,
                源码校验={p.name: sha(p) for p in HERE.iterdir()
                           if p.suffix in (".py", ".cpp", ".hpp")})


def format_metric(cell, accuracy):
    if not cell:
        return "待测"
    if accuracy:
        value = f"{100 * cell['均值']:.2f}%"
        error = f"{100 * cell['样本标准差']:.2f} 个百分点" if cell["样本标准差"] is not None else ""
    else:
        value = f"{cell['均值']:.4f}"
        error = f"{cell['样本标准差']:.4f}" if cell["样本标准差"] is not None else ""
    return f"{value} ± {error}" if error else f"{value}（单种子）"


def markdown(summary):
    stats, native = summary["三臂统计"], summary["原生测试"]
    sparse_rows = [r for r in summary["训练记录"] if r["differentiation"]]
    lines = ["# 十六柱联合多模态实验", ""]
    if summary["训练单元数"] == 9:
        dense4, top4, dense16 = (stats[arm] for arm in ARMS)
        vision4 = 100 * (top4["CIFAR"]["均值"] - dense4["CIFAR"]["均值"])
        vision16 = 100 * (top4["CIFAR"]["均值"] - dense16["CIFAR"]["均值"])
        clean4 = top4["ETT-clean"]["均值"] - dense4["ETT-clean"]["均值"]
        stress4 = top4["ETT-stress"]["均值"] - dense4["ETT-stress"]["均值"]
        lines += [f"三臂三种子均完成固定联合预算。择四图像准确率相对四柱稠密、十六柱稠密分别变化 "
                  f"**{vision4:+.2f}、{vision16:+.2f} 个百分点**。"
                  f"择四时序干净／压力均方误差相对四柱稠密变化 **{clean4:+.4f}／{stress4:+.4f}**。"]
        modes = (("A4-L128", 1 / 12, .01), ("MQAR-L256", 1 / 64, .003))
        if all(abs(stats[arm][key]["均值"] - chance) < band
               for arm in ARMS for key, chance, band in modes):
            lines += ["符号和联想两项外推的三臂均值均接近均匀猜测，分别约为 8.33% 和 1.56%。"
                      "在本次联合训练预算内，两项外推还未学成。"]
    else:
        lines += [f"远端已取得 **{summary['训练单元数']}/9** 个完整训练与测试单元。三臂结论待全部单元完成。"]
    if sparse_rows:
        nmis = [row["differentiation"]["nmi"] for row in sparse_rows]
        nmi_text = "、".join(f"{v:.4f}" for v in nmis)
        change = "、".join(f"{row['evolution'][0]['nmi']:.4f} 到 {row['evolution'][-1]['nmi']:.4f}"
                          for row in sparse_rows)
        lines += [f"微柱与模态的测试集归一化互信息为 **{nmi_text}**。固定审计集上，"
                  f"对应种子的训练前后变化为 {change}。"]
    if native:
        speed = native["dense16_over_top4_mean"]
        error = max(max(r["max_abs_per_mode"]) for r in native["arms"])
        passed = all(r["passed"] for r in native["arms"])
        lines += [f"AArch64 单核十六柱择四相对十六柱稠密的实测墙钟加速为 **{speed:.3f} 倍**"
                  f"（{'达到' if speed >= 3 else '低于'}三倍目标）。"
                  f"三臂最大逐拍误差为 **{error:.3g}**，分配与等价性合并门禁"
                  f"**{'通过' if passed else '失败'}**。"]
    else:
        lines += ["已编译 AArch64 原生运行时。权重回放、分配和延迟指标待测。"]
    lines += ["", "**RK3588 实板验收待完成。**", "",
              "## 三臂实测", "",
              "同种子共用四个数据流。表中百分比的离散度为百分点，其余为均方误差的样本标准差。"
              "准确率越高越好，均方误差越低越好。", "",
              "| 测试 | 四柱稠密 | 十六柱择四 | 十六柱稠密 |", "|---|---:|---:|---:|"]
    for key, (label, accuracy) in METRICS.items():
        cells = [format_metric(stats.get(arm, {}).get(key), accuracy) for arm in ARMS]
        lines += ["| " + " | ".join((label, *cells)) + " |"]
    if summary["训练记录"]:
        lines += ["", "| 实验臂 | 种子 | 训练分钟 | 含评估分钟 | 显存峰值（兆字节） |",
                  "|---|---:|---:|---:|---:|"]
        for r in summary["训练记录"]:
            lines += [f"| {ARMS[r['arm']]} | {r['seed']} | {r['training_seconds'] / 60:.2f} | "
                      f"{r['elapsed_seconds'] / 60:.2f} | {r['gpu_reserved_peak_bytes'] / 2**20:.0f} |"]
    lines += ["", "## 分化与环路", "",
              "每个模态内先按测试拍数归一化，再令四个模态等权。频率矩阵列和为 4。"
              "归一化互信息取两倍互信息除以柱与模态边际熵之和。"
              "每拍四柱等权计数时，四模态各占四根互斥柱的理论分数为 0.667。"
              "专用柱在等权分布下有一个模态占比严格超过一半。"
              "环计数要求本拍区内第 1、2、3 号柱同时唤醒，前一拍第 3 号柱唤醒，且反馈系数通过剪枝阈值。"
              "图中热图与脑区占比保留种子 0 的物理索引。另两个种子的索引可能重排，完整矩阵见结果数据。"
              "各模态有各自的编码器，路由器只接收编码后的特征。训练前的固定审计集能量化初始化已产生的分化。"]
    if sparse_rows:
        lines += ["", "| 种子 | 归一化互信息 | 条件分化熵（比特） | 专用／通才／休眠柱 | 剪枝后反馈数 | 四模态活跃环数 |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for r in sparse_rows:
            a = r["differentiation"]
            loops = "／".join(str(v["active_areas"]) for v in a["rings"])
            retained = sum(v != 0 for v in r["feedback"])
            lines += [f"| {r['seed']} | {a['nmi']:.4f} | {a['conditional_mode_entropy_bits']:.4f} | "
                      f"{a['dedicated']}／{a['shared']}／{a['dormant']} | {retained} | {loops} |"]
    lines += ["", "## 原生测量", "",
              "运行时接收四种已编码的 48 维输入，计时覆盖路由、微柱、反馈、黑板和输出归一化。"
              "输入编码与任务输出头由离线模型执行。每个种子 0 模型的回放使用同一批原始测试案例，"
              "再由各自训练的编码器生成输入。盲比参考沿用原版规范微柱，每拍核对全 48 维输出和唤醒掩码。"]
    if native:
        lines += ["", f"本地 WSL2 的 Cortex-X925 绑定第 {native['cpu']} 号虚拟核。"
                  f"内核版本为 `{native['kernel']}`，编译器版本为 `{native['compiler']}`。"
                  f"每臂 {native['samples_per_arm']:,} 拍，按 {native['block_ticks']} 拍为块，"
                  "十六柱稠密、十六柱择四、四柱稠密对称交错；表内分位数使用最近秩。"
                  f"计时器对测均值为 {native['clock_overhead_mean_ns']:.1f} 纳秒，保留在耗时中。", "",
                  "| 实验臂 | 均值（微秒） | 中位／第 95／第 99 百分位（微秒） | 运行时静态字节 | "
                  "20 万拍 C 分配／释放 | 20 万拍 C++ 分配／释放 | 最大误差 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in native["arms"]:
            quant = "／".join(f"{r[p]:.2f}" for p in ("p50_us", "p95_us", "p99_us"))
            lines += [f"| {ARMS[r['arm']]} | {r['mean_us']:.2f} | {quant} | {r['static_bytes']:,} | "
                      f"{r['c_alloc']}／{r['c_free']} | {r['cpp_alloc']}／{r['cpp_free']} | "
                      f"{max(r['max_abs_per_mode']):.3g} |"]
        sensors = ("绑定核频率或温度接口在 WSL2 中未暴露"
                   if min(native["frequency_khz_before"], native["thermal_zone0_millic_before"]) < 0
                   else "测前测后频率和温度见结果数据")
        lines += ["", f"{sensors}。原始单拍耗时、最大观测值、帧掩码错配计数和长跑总耗时见结果数据。"
                  "链接分配钩子设有正对照，覆盖本运行时链接单元的通用分配接口和全局 C++ 分配接口。"
                  "非有限输入拒绝后继续逐拍校验状态，重置随真实序列边界进入计时。"]
    lines += ["", "## 实验协议与验收范围", "",
              "- 十六柱分四区，每柱宽 48、四头、前馈内宽 96，共 40,232 参数。"
              "两种十六柱单元的规范柱合计 643,712 参数，四柱单元为 160,928 参数。"
              "区内基底链仅消费直接前驱本拍的输出，第 3 号柱反馈至第 1 号柱延迟一拍。",
              "- 丘脑路由由区域分和柱分相加，再按分数取四个，平局优先低索引。"
              "失活柱的三份状态冻结。训练用硬掩码、带直通梯度的黑板权重和跨模态边际熵平衡。"
              "GPU 稀疏投影跳过失活样本，点算子保留固定形状，端侧整体跳过未唤醒柱。",
              "- 反馈初值 0.15，绝对值惩罚系数 0.001，导出时将绝对值低于 0.001 的反馈清零。"
              "符号与联想的随机流按种子和轮次派生，联想保留 32 对键值并修正为零基查询槽。",
              "- 图像采用全部 10,000 张官方测试图，图像块为 4×4。时序沿用前 12 月训练、"
              "随后 4 月验证、再后 4 月测试的分割。均方误差在训练段统计量标准化后的通道上计算。"
              "传感器压力为整窗 10% 随机通道关闭和标准差 0.25 的高斯噪声。",
              "- 端侧部署候选为 C++20 单头运行时，依赖标准库和 AArch64 NEON。"
              "构建选项为 `-std=c++20 -O3 -mcpu=cortex-a76 -ffp-contract=off -Wall -Wextra -Werror`。"
              "CPU 实验门槛为三倍墙钟加速、20 万拍零分配和最大绝对误差严格小于 0.00001。",
              "- 实时控制周期、截止时间、实板尾延迟、功耗与温度限值待定。硬封顶将每拍柱计算数限制为四，"
              "实测最大值仅覆盖本次工况。Linux 调度、热降频与 RK3588 的最坏情况上界仍待验证。"]
    if summary["训练记录"]:
        r = summary["训练记录"][0]
        batch_text = "、".join(map(str, r["batches"]))
        total = sum(v["elapsed_seconds"] for v in summary["训练记录"]) / 60
        lines += [f"- 远端训练为 RTX 5070 Ti 笔记本显卡与 PyTorch {r['torch_version']}，"
                  f"每臂每种子固定 {r['rounds']:,} 轮，每轮四模态各更新一次，批量分别为 {batch_text}。"
                  f"已完成单元含评估累计 {total:.2f} 分钟。按预设末轮评估，训练损失轨迹保存在结果数据中。"
                  "固定更新次数与任务采样量用于公平比较，收敛程度由损失和测试成绩判断。"]
    lines += ["", "## 复现", "",
              "在远端工作目录使用 Python 3.11，将本目录的两个训练文件与原版规范微柱的仓库依赖、"
              "已校验的两份数据放在可访问路径。设置 `SCALE16_REFERENCE` 指向包含 `runs` 的脑区研究目录，"
              "依次运行 `python run.py train` 和 `python run.py export`。导出在 CPU 上执行。", "",
              "在 ARM64 WSL2 用以下命令生成原生记录。核心权重和逐拍回放由导出命令生成。", "",
              "```bash",
              "export CUDA_VISIBLE_DEVICES=-1",
              "g++ -std=c++20 -O3 -mcpu=cortex-a76 -ffp-contract=off -Wall -Wextra -Werror "
              "-fno-builtin-malloc -fno-builtin-free bench.cpp "
              "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=reallocarray,"
              "--wrap=aligned_alloc,--wrap=memalign,--wrap=posix_memalign,--wrap=free -o /tmp/scale16_bench",
              "taskset -c 19 /tmp/scale16_bench /path/to/native > /path/to/native/native.json",
              "```", "",
              "汇总命令为 `python -W error report.py 测量目录 --native 原生记录路径 --fonts 微软雅黑字体目录`。"]
    lines += ["", "![三臂、分化及原生墙钟四联图](scale16_results.png)", ""]
    return "\n".join(lines)


def plot(summary, fonts):
    regular, bold = (fonts / name for name in ("msyh.ttc", "msyhbd.ttc"))
    for path in (regular, bold):
        fontManager.addfont(path)
    plt.rcParams.update({"font.family": FontProperties(fname=regular).get_name(), "font.size": 10,
                         "axes.unicode_minus": False, "figure.facecolor": "#f7f9fa",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "#f7f9fa"})
    titlefont = FontProperties(fname=bold, size=16)
    fig = plt.figure(figsize=(18.4, 12.2))
    fig.text(.045, .955, "十六柱联合多模态实验", fontproperties=FontProperties(fname=bold, size=24),
             color="#142638")
    fig.text(.045, .923, "三臂同流训练  ·  硬上限四柱  ·  原生单核验证", color="#415870", fontsize=12)
    fig.text(.045, .017, "本地为 ARM64 WSL2 主机测量，RK3588 实板验收待完成。",
             color="#415870", fontsize=10)
    grid = fig.add_gridspec(2, 2, left=.07, right=.94, top=.85, bottom=.10, wspace=.34, hspace=.46)
    titles = ("四模态成绩", "微柱唤醒频率", "脑区分布与分化演化", "原生单核墙钟")
    for x, y, text in zip((.07, .573, .07, .573), (.878, .878, .432, .432), titles, strict=True):
        fig.text(x, y, text, fontproperties=titlefont, color="#142638")
    stats = summary["三臂统计"]
    labels = ("四柱", "择四", "十六柱")
    scores = grid[0, 0].subgridspec(2, 2, wspace=.62, hspace=.68)
    for i, key in enumerate(("A4-L128", "MQAR-L256", "CIFAR", "ETT-clean")):
        ax = fig.add_subplot(scores[i // 2, i % 2])
        ax.set_title(MODES[i], loc="left", fontsize=11)
        for j, (arm, color) in enumerate(zip(ARMS, COLORS, strict=True)):
            entry = stats.get(arm, {}).get(key)
            if entry:
                scale = 1 if i == 3 else 100
                avg = entry["均值"] * scale
                ax.bar(j, avg, color=color, width=.61, zorder=2)
                ax.scatter(np.linspace(j - .18, j + .18, len(entry["实测"])),
                           np.asarray(entry["实测"]) * scale, color="#132435",
                           edgecolor="white", linewidth=.6, s=23, zorder=3)
        ax.set_xticks(range(3), labels)
        ax.set_ylabel("均方误差" if i == 3 else "准确率（%）")
        if i != 3:
            ax.set_ylim(0, 105)
            ax.set_yticks((0, 50, 100))
        elif not stats:
            ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=.22, zorder=0)
    rows = [r for r in summary["训练记录"] if r["differentiation"]]
    seed0 = next((r for r in rows if r["seed"] == 0), None)
    heat = fig.add_subplot(grid[0, 1])
    if seed0:
        fractions = np.array(seed0["differentiation"]["frequencies"]) * 100
        img = heat.imshow(fractions.T, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
        for m in range(4):
            for c in range(16):
                v = fractions[c, m]
                heat.text(c, m, f"{v:.0f}", ha="center", va="center",
                          color="white" if v > 52 else "#142638", fontsize=8)
        for c in (3.5, 7.5, 11.5):
            heat.axvline(c, color="white", linewidth=2)
        fig.colorbar(img, ax=heat, pad=.025, label="单模态唤醒率（%）")
        heat.set_xticks(range(16), range(16), fontsize=8)
        heat.set_yticks(range(4), MODES)
        heat.set_xlabel("种子零的微柱索引")
    else:
        heat.text(.5, .5, "等待十六柱择四测试", ha="center", va="center", transform=heat.transAxes)
        heat.set_xticks([])
        heat.set_yticks([])

    lower = grid[1, 0].subgridspec(1, 2, wspace=.52)
    area, evolution = (fig.add_subplot(lower[0, i]) for i in range(2))
    if seed0:
        area_share = np.array(seed0["differentiation"]["area_activation_mass"]) * 100
        base = np.zeros(4)
        for i, color in enumerate(("#34678e", "#0e9278", "#cea552", "#7a527d")):
            area.bar(range(4), area_share[:, i], bottom=base, width=.68, color=color, label=f"脑区 {i}")
            base += area_share[:, i]
        area.legend(loc="upper center", bbox_to_anchor=(.5, -.10), ncols=2, frameon=False, fontsize=8)
    area.set_xticks(range(4), ("符号", "联想", "图像", "时序"))
    area.set_ylim(0, 100)
    area.set_ylabel("唤醒占比（%）")
    for r in rows:
        curve = r["evolution"]
        evolution.plot([v["round"] for v in curve], [v["nmi"] for v in curve], marker="o",
                       color=COLORS[r["seed"]], label=f"种子 {r['seed']}")
    if rows:
        evolution.legend(frameon=False, fontsize=8)
    else:
        evolution.set_ylim(0, 1)
    evolution.set_xlabel("训练轮次")
    evolution.set_ylabel("归一化互信息")
    evolution.grid(axis="y", alpha=.22)
    bench_grid = grid[1, 1].subgridspec(1, 2, width_ratios=(3, 1.25), wspace=.6)
    latency, speed = (fig.add_subplot(bench_grid[0, i]) for i in range(2))
    native = summary["原生测试"]
    if native:
        ymax = 0.
        for r, color in zip(native["arms"], COLORS, strict=True):
            idx = r["arm"]
            quantile = [r[k] for k in ("p50_us", "p95_us", "p99_us")]
            ymax = max(ymax, *quantile)
            latency.bar(np.arange(3) + (idx - 1) * .23, quantile,
                        color=color, width=.21, label=labels[idx])
        latency.set_ylim(0, ymax * 1.22)
        latency.legend(loc="upper center", ncols=3, frameon=False, fontsize=8)
        gain = native["dense16_over_top4_mean"]
        speed.bar((0, 1), (1, gain), width=.62, color=(COLORS[2], COLORS[1]))
        speed.axhline(3., color="#aa7930", linestyle="--", linewidth=1.)
        speed.set_ylim(0, max(gain, 3) * 1.23)
        speed.text(1, gain, f"{gain:.2f}", ha="center", va="bottom", fontsize=10)
    else:
        latency.text(.5, .5, "等待原生回放", ha="center", va="center", transform=latency.transAxes)
    latency.set_xticks(range(3), ("中位", "第 95", "第 99"))
    latency.set_ylabel("单拍延迟（微秒）")
    speed.set_xticks((0, 1), ("十六柱", "择四"))
    speed.set_ylabel("平均延迟加速（倍）")
    fig.savefig(HERE / "scale16_results.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--fonts", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts")
    args = parser.parse_args()
    summary = collect(args.measurements, args.native)
    content = json.dumps(summary, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(content.encode("utf-8")) >= 2_000_000:
        raise ValueError("汇总数据超过二兆字节")
    plot(summary, args.fonts)
    (HERE / "scale16_summary.json").write_text(content, encoding="utf-8")
    (HERE / "README.md").write_text(markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
