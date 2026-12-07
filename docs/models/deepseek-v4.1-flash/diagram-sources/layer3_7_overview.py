"""Layer 3～7 通用单层整层图：独立本层计算，复用Layer2的Global KV与索引。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tensor_api import Dimension, LineStyle, base, connect, default_dimension_size, diagram, op, point, subgraph, tensor

BS = Dimension("B×S", 8)
# 按完整 block 留净空，为下一步显式走线保留统一通道。
vertical_gap = 1.5
branch_gap = 1.6
input_gap = 2.0
# 单个Attention模块的三行摘要高度由MoE六处净空均匀吸收。
moe_gap = 1.9


def dimension_size(d):
    # 只压缩隐藏维的统一映射；四路横排仍保留真实 shape。
    return {5120: 2.0}.get(d, default_dimension_size(d))


with diagram(dimension_size=dimension_size) as drawing:
    attn_gather = op(title="mHC 汇聚", fill="green")
    base(attn_gather)

    with subgraph("本层四路输入") as inputs:
        X0 = tensor(BS, 5120, label=r"$X_0$", fill="blue")
        base(X0)
        X1 = tensor(BS, 5120, label=r"$X_1$", fill="blue")
        X2 = tensor(BS, 5120, label=r"$X_2$", fill="blue")
        X3 = tensor(BS, 5120, label=r"$X_3$", fill="blue")

    ZA = tensor(BS, 5120, label=r"$Z_A$", fill="blue")
    normA = op(title="RMSNorm", fill="green")
    NA = tensor(BS, 5120, label=r"$N_A$", fill="blue")
    # l属于3～7；共享输入收在摘要中，本层权重与Local KV缓存独立。
    attention = op(
        title="Sparse Attention",
        content=[
            "本层生成 Q / Local KV",
            "复用 Layer 2：Global KV / Top-K 索引",
            "本层合并、注意力与输出投影",
        ],
        fill="orange",
    )
    OA = tensor(BS, 5120, label=r"$O_A$", fill="blue")
    attn_fuse = op(title="mHC 残差融合", fill="green")

    with subgraph("Attention输出四路") as middle:
        H0 = tensor(BS, 5120, label=r"$H_0$", fill="blue")
        base(H0)
        H1 = tensor(BS, 5120, label=r"$H_1$", fill="blue")
        H2 = tensor(BS, 5120, label=r"$H_2$", fill="blue")
        H3 = tensor(BS, 5120, label=r"$H_3$", fill="blue")

    # 同一层级定位以允许主列跨列 shape 对齐；不把整列套入组。
    ffn_gather = op(title="mHC 汇聚", fill="green")
    # 两侧四路行比主算子宽，给完整维度标注留下净空。
    ZF = tensor(BS, 5120, label=r"$Z_F$", fill="blue")
    normF = op(title="RMSNorm", fill="green")
    NF = tensor(BS, 5120, label=r"$N_F$", fill="blue")
    moe = op(title="MoE FFN", fill="green")
    OF = tensor(BS, 5120, label=r"$O_F$", fill="blue")
    ffn_fuse = op(title="mHC 残差融合", fill="green")

    with subgraph("交给下一层的四路输出") as outputs:
        Y0 = tensor(BS, 5120, label=r"$Y_0$", fill="blue")
        base(Y0)
        Y1 = tensor(BS, 5120, label=r"$Y_1$", fill="blue")
        Y2 = tensor(BS, 5120, label=r"$Y_2$", fill="blue")
        Y3 = tensor(BS, 5120, label=r"$Y_3$", fill="blue")

    # 系数生成读四路，pre交给下一子层，post/comb归当前融合。
    mixesA = op(title="mHC 混合系数生成", fill="green")
    with subgraph("Attention当前融合系数") as coeffA:
        postA = tensor(BS, 4, label=r"$\mathrm{attn\_post}$", fill="blue")
        base(postA)
        combA = tensor(BS, 16, label=r"$\mathrm{attn\_comb}$", fill="blue")
    pre_in = tensor(BS, 4, label=r"$p^{(l-1)}_{\mathrm{next}}$", fill="blue")

    preA = tensor(BS, 4, label=r"$\mathrm{attn\_pre}$", fill="blue")
    mixesF = op(title="mHC 混合系数生成", fill="green")
    with subgraph("MoE当前融合系数") as coeffF:
        postF = tensor(BS, 4, label=r"$\mathrm{ffn\_post}$", fill="blue")
        base(postF)
        combF = tensor(BS, 16, label=r"$\mathrm{ffn\_comb}$", fill="blue")
    pre_out = tensor(BS, 4, label=r"$p^{(l)}_{\mathrm{next}}=\mathrm{ffn\_pre}$", fill="blue")

    # 全部真实节点已声明；以下只通过block净空与shape中心定位。
    X1.at(X0, right=0.30)
    X1.align_y(X1.shape(1/2), X0.shape(1/2))
    X2.at(X1, right=0.30)
    X2.align_y(X2.shape(1/2), X1.shape(1/2))
    X3.at(X2, right=0.30)
    X3.align_y(X3.shape(1/2), X2.shape(1/2))
    inputs.at(attn_gather, up=input_gap)
    inputs.align_x(inputs.block(1/2), attn_gather.shape(1/2))
    ZA.at(attn_gather, down=vertical_gap)
    ZA.align_x(ZA.shape(1/2), attn_gather.shape(1/2))
    normA.at(ZA, down=vertical_gap)
    normA.align_x(normA.shape(1/2), ZA.shape(1/2))
    NA.at(normA, down=vertical_gap)
    NA.align_x(NA.shape(1/2), normA.shape(1/2))
    attention.at(NA, down=vertical_gap)
    attention.align_x(attention.shape(1/2), NA.shape(1/2))
    OA.at(attention, down=vertical_gap)
    OA.align_x(OA.shape(1/2), attention.shape(1/2))
    attn_fuse.at(OA, down=vertical_gap)
    attn_fuse.align_x(attn_fuse.shape(1/2), OA.shape(1/2))
    H1.at(H0, right=0.30)
    H1.align_y(H1.shape(1/2), H0.shape(1/2))
    H2.at(H1, right=0.30)
    H2.align_y(H2.shape(1/2), H1.shape(1/2))
    H3.at(H2, right=0.30)
    H3.align_y(H3.shape(1/2), H2.shape(1/2))
    middle.at(attn_fuse, down=vertical_gap)
    middle.align_x(middle.block(1/2), attn_fuse.shape(1/2))
    ffn_gather.at(attn_fuse, right=10.0)
    ffn_gather.align_y(ffn_gather.shape(1/2), attn_fuse.shape(1/2))
    ZF.at(ffn_gather, up=moe_gap)
    ZF.align_x(ZF.shape(1/2), ffn_gather.shape(1/2))
    normF.at(ZF, up=moe_gap)
    normF.align_x(normF.shape(1/2), ZF.shape(1/2))
    NF.at(normF, up=moe_gap)
    NF.align_x(NF.shape(1/2), normF.shape(1/2))
    moe.at(NF, up=moe_gap)
    moe.align_x(moe.shape(1/2), NF.shape(1/2))
    OF.at(moe, up=moe_gap)
    OF.align_x(OF.shape(1/2), moe.shape(1/2))
    ffn_fuse.at(OF, up=moe_gap)
    ffn_fuse.align_x(ffn_fuse.shape(1/2), OF.shape(1/2))
    Y1.at(Y0, right=0.30)
    Y1.align_y(Y1.shape(1/2), Y0.shape(1/2))
    Y2.at(Y1, right=0.30)
    Y2.align_y(Y2.shape(1/2), Y1.shape(1/2))
    Y3.at(Y2, right=0.30)
    Y3.align_y(Y3.shape(1/2), Y2.shape(1/2))
    outputs.at(ffn_fuse, up=vertical_gap)
    outputs.align_x(outputs.block(1/2), ffn_fuse.shape(1/2))
    mixesA.at(inputs, left=1.0)
    mixesA.align_y(mixesA.shape(1/2), attn_gather.shape(1/2))
    combA.at(postA, right=0.50)
    combA.align_y(combA.shape(1/2), postA.shape(1/2))
    coeffA.at(mixesA, down=branch_gap)
    coeffA.align_x(coeffA.block(1/2), mixesA.shape(1/2))
    pre_in.at(attn_gather, right=0.70)
    pre_in.align_y(pre_in.shape(1/2), attn_gather.shape(1/2))
    preA.at(ffn_gather, down=branch_gap)
    preA.align_x(preA.shape(1/2), ffn_gather.shape(1/2))
    mixesF.at(outputs, right=1.0)
    mixesF.align_y(mixesF.shape(1/2), ffn_gather.shape(1/2))
    combF.at(postF, right=0.50)
    combF.align_y(combF.shape(1/2), postF.shape(1/2))
    coeffF.at(mixesF, up=branch_gap)
    coeffF.align_x(coeffF.block(1/2), mixesF.shape(1/2))
    pre_out.at(outputs, right=1.0)
    pre_out.align_y(pre_out.shape(1/2), outputs.block(1/2))


    # 单路支线1.4pt、四路集合公共干线2.8pt；重合段是传递带，不是求和。
    line = LineStyle(width=1.4, color="black")
    for x in (inputs.X0, inputs.X1, inputs.X2, inputs.X3):
        # 同一来源的三个去向共享四路集合水平带，分发到入口、系数与残差。
        bus = point(x=x.shape(1/2), y=inputs.block(1), dy=0.65)
        connect(x.shape.bottom(), attn_gather.block.top(), line, via=[bus,
            point(x=attn_gather.shape(1/2), y=inputs.block(1), dy=0.65)], segment_widths=[1.4, 2.8, 2.8])
        connect(x.shape.bottom(), mixesA.block.top(), line, via=[bus,
            point(x=mixesA.shape(1/2), y=inputs.block(1), dy=0.65)], segment_widths=[1.4, 2.8, 2.8])
        connect(x.shape.bottom(), attn_fuse.block.right(), line, via=[bus,
            point(x=inputs.block(1), y=inputs.block(1), dx=0.55, dy=0.65),
            point(x=inputs.block(1), y=attn_fuse.shape(1/2), dx=0.55)], segment_widths=[1.4, 2.8, 2.8, 2.8])

    # 输入pre来自第l−1层；attn_pre供本层MoE，ffn_pre交给第l+1层。
    # 两条单路计算链与pre；端点使用block以保护维度与外置名称。
    for a, b in ((attn_gather, ZA), (ZA, normA), (normA, NA), (NA, attention), (attention, OA), (OA, attn_fuse)):
        connect(a.block.bottom(a.shape(1/2)), b.block.top(b.shape(1/2)), line)
    for a, b in ((ffn_gather, ZF), (ZF, normF), (normF, NF), (NF, moe), (moe, OF), (OF, ffn_fuse)):
        connect(a.block.top(a.shape(1/2)), b.block.bottom(b.shape(1/2)), line)
    connect(pre_in.block.left(pre_in.shape(1/2)), attn_gather.block.right(), line)
    connect(preA.block.top(preA.shape(1/2)), ffn_gather.block.bottom(), line)

    for h in (middle.H0, middle.H1, middle.H2, middle.H3):
        connect(attn_fuse.block.bottom(), h.block.top(h.shape(1/2)), line, via=[
            point(x=attn_fuse.shape(1/2), y=middle.block(0), dy=-0.65),
            point(x=h.shape(1/2), y=middle.block(0), dy=-0.65)], segment_widths=[2.8, 2.8, 1.4])
        hbus = point(x=h.shape(1/2), y=middle.block(1), dy=1.3)
        connect(h.shape.bottom(), ffn_gather.block.left(), line, via=[hbus,
            point(x=ffn_gather.block(0), y=middle.block(1), dx=-0.65, dy=1.3),
            point(x=ffn_gather.block(0), y=ffn_gather.shape(1/2), dx=-0.65)], segment_widths=[1.4, 2.8, 2.8, 2.8])
        connect(h.shape.bottom(), mixesF.block.bottom(), line, via=[hbus,
            point(x=mixesF.shape(1/2), y=middle.block(1), dy=1.3)], segment_widths=[1.4, 2.8, 2.8])
        connect(h.shape.bottom(), ffn_fuse.block.left(), line, via=[hbus,
            point(x=inputs.block(1), y=middle.block(1), dx=1.25, dy=1.3),
            point(x=inputs.block(1), y=ffn_fuse.shape(1/2), dx=1.25)], segment_widths=[1.4, 2.8, 2.8, 2.8])
    for y in (outputs.Y0, outputs.Y1, outputs.Y2, outputs.Y3):
        connect(ffn_fuse.block.top(), y.block.bottom(y.shape(1/2)), line, via=[
            point(x=ffn_fuse.shape(1/2), y=outputs.block(1), dy=0.65),
            point(x=y.shape(1/2), y=outputs.block(1), dy=0.65)], segment_widths=[2.8, 2.8, 1.4])

    # 两套当前融合系数互不合流；pre单独从生成模块送到下一入口/层输出。
    for coef, fraction in ((coeffA.postA, 1/4), (coeffA.combA, 3/4)):
        connect(mixesA.block.bottom(fraction), coef.block.top(coef.shape(1/2)), line, via=[
            point(x=mixesA.shape(fraction), y=mixesA.block(1), dy=0.65),
            point(x=coef.shape(1/2), y=mixesA.block(1), dy=0.65)])
    for coef, fraction in ((coeffA.postA, 2/3), (coeffA.combA, 1/3)):
        connect(coef.block.bottom(coef.shape(1/2)), attn_fuse.block.left(fraction), line, via=[
            point(x=coef.shape(1/2), y=attn_fuse.block(fraction))])
    connect(mixesA.block.left(), preA.block.bottom(preA.shape(1/2)), line, via=[
        point(x=coeffA.block(0), y=mixesA.shape(1/2), dx=-0.7),
        point(x=coeffA.block(0), y=preA.block(1), dx=-0.7, dy=1.25),
        point(x=preA.shape(1/2), y=preA.block(1), dy=1.25)])
    for coef, fraction in ((coeffF.postF, 1/4), (coeffF.combF, 3/4)):
        connect(mixesF.block.top(fraction), coef.block.bottom(coef.shape(1/2)), line, via=[
            point(x=mixesF.shape(fraction), y=mixesF.block(0), dy=-0.65),
            point(x=coef.shape(1/2), y=mixesF.block(0), dy=-0.65)])
    for coef, fraction in ((coeffF.postF, 2/3), (coeffF.combF, 1/3)):
        connect(coef.block.top(coef.shape(1/2)), ffn_fuse.block.right(fraction), line, via=[
            point(x=coef.shape(1/2), y=ffn_fuse.block(fraction))])
    connect(mixesF.block.right(), pre_out.shape.right(1/2), line, via=[
        point(x=coeffF.block(1), y=mixesF.shape(1/2), dx=0.8),
        point(x=coeffF.block(1), y=pre_out.shape(1/2), dx=0.8)])


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / ".build" / "layer3_7_overview"
    paths = drawing.render(output)
    print(f"nodes={sum(hasattr(e, 'kind') for e in drawing.elements)}; connections={len(drawing.connections)}")
    for variant in ("formal", "debug"):
        print(f"{variant}: {paths[variant]['png']}")
    print(f"geometry: {paths['geometry']}")
