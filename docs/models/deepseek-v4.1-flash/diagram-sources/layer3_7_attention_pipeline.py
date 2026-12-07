"""Layer 3～7 对照版：保留 Layer 2 原骨架，灰显不执行的两个模块。

添加 --layout-only 参数，单独输出零连线的节点布局快照。
沿用已确认构图，模块标题不使用章节编号。
"""
from pathlib import Path
import sys

sys.path.insert(0, r"C:/Users/dzx25/Documents/Codex/2026-10-09/github-myblob/work/tensor-dsl-v2")
from tensor_api import Dimension, LineStyle, base, connect, default_dimension_size, diagram, op, point, tensor

BS = Dimension(r"$B\times S$", 8)
BSL = Dimension(r"$B\times S_L$", 8)
BSG = Dimension(r"$B\times S_G$", 16)
BScomp = Dimension(r"$B\times S_{\mathrm{comp}}$", 4)
k = Dimension(r"$k$", 32)
K = Dimension(r"$K$", 40)
layout_only = "--layout-only" in sys.argv


def dimension_size(d):
    # 全轴、全节点共享尺寸映射，绝不交换前两个轴。
    return {64: 1.65, 512: 1.8, 1280: 2.1, 5120: 2.5}.get(d, default_dimension_size(d))


with diagram(dimension_size=dimension_size) as drawing:
    compressor = op(title="Compressor", content=[
        "两 token 压缩 / 状态更新",
        r"$KV_{\mathrm{comp}}\ \text{未旋转}$",
    ], fill="#E5E7EB", border="#969DA3")
    base(compressor)
    qlocal = op(title="Q / Local KV", content=[
        "Partial RoPE / Local Cache",
    ], fill="green")
    indexer = op(title="Indexer", content=[
        r"$k=\min(512,S_G)$",
        r"$\text{Index Key Cache}:[B,S_G,128]$",
        "已含 Local 偏移；无效 −1",
    ], fill="#E5E7EB", border="#969DA3")
    organize = op(title="KV / 索引组织", content=[
        "复用 Layer 2 的 Global KV / 索引",
        "Global KV 不再旋转 / 更新缓存",
        "KV / 索引合并、逻辑 Gather",
    ], fill="orange")
    attention = op(title="稀疏注意力与输出", content=[
        "Local + Global / Sink Softmax",
        r"$O':[B,S,64,512]$",
        "逆 RoPE / 输出投影",
    ], fill="green")

    X = tensor(BS, 5120, label=r"$X$", fill="blue")
    Q = tensor(BS, 64, 512, label=r"$Q$", fill="blue")
    Qr = tensor(BS, 1280, label=r"$Q_r$", fill="#E5E7EB", border="#969DA3")
    KV_L = tensor(BSL, 512, label=r"$KV_L$", fill="blue")
    KVcomp = tensor(BScomp, 512, label=r"$KV_{\mathrm{comp}}$", fill="#E5E7EB", border="#969DA3")
    IG = tensor(BS, k, label=r"$I_G^{(2)}$", fill="blue")
    Cwin = tensor(BS, K, 512, label=r"$C_{\mathrm{win}}$", fill="blue")
    Mask = tensor(BS, K, label="Mask", fill="blue")
    KV_G = tensor(BSG, 512, label=r"$KV_G^{(2)}$", fill="blue")
    O = tensor(BS, 5120, label=r"$O$", fill="blue")

    # 两路生成上下排布；所有间距均为完整 block 之间的净空。
    qlocal.at(compressor, up=3.8)
    qlocal.align_x(qlocal.shape(1/2), compressor.shape(1/2))
    X.at(compressor, left=3.0)
    X.align_y(X.shape(1/2), qlocal.shape(1/2))
    KVcomp.at(compressor, right=1.0)
    KVcomp.align_y(KVcomp.shape(1/2), compressor.shape(1/2))
    indexer.at(KVcomp, right=1.4)
    indexer.align_y(indexer.shape(1/2), compressor.shape(1/2))
    IG.at(indexer, right=1.0)
    IG.align_y(IG.shape(1/2), indexer.shape(1/2))
    organize.at(IG, right=1.0)
    organize.align_y(organize.shape(1/2), indexer.shape(1/2))
    Qr.at(indexer, up=2.5)
    Qr.align_x(Qr.shape(1/2), indexer.shape(1/2))
    KV_L.at(organize, up=4.1)
    KV_L.align_x(KV_L.shape(1/2), organize.shape(1/4))
    Q.at(qlocal, up=1.2)
    Q.align_x(Q.shape.front(1/2), qlocal.shape(1/2))
    Cwin.at(organize, right=1.3)
    Cwin.align_y(Cwin.shape(1/2), attention.shape(1/2))
    Mask.at(Cwin, down=1.0)
    Mask.align_x(Mask.shape(1/2), Cwin.shape.front(1/2))
    attention.at(Cwin, right=1.5)
    attention.align_y(attention.shape(1/2), organize.shape(1/2))
    O.at(attention, right=1.0)
    O.align_y(O.shape(1/2), attention.shape(1/2))

    KV_G.at(KVcomp, down=2.2)
    KV_G.align_x(KV_G.shape(1/2), KVcomp.shape(1/2))

    if not layout_only:
        flow = LineStyle(width=1.4, color="black")
        inactive = LineStyle(width=1.4, color="#A0A7AE", line="dashed")
        # 灰色虚线仅示原 Layer 2 路径；黑色实线才是复用层真实执行依赖。
        # 灰线保留原 Layer 2 对照支路；当前 X 只真实供给 Q / Local KV。
        xbus = point(x=X.block(1), y=X.shape(1/2), dx=0.85)
        connect(X.block.right(X.shape(1/2)), compressor.block.left(), inactive, via=[
            xbus, point(x=X.block(1), y=compressor.shape(1/2), dx=0.85)])
        connect(X.block.right(X.shape(1/2)), indexer.block.left(1/5), inactive, via=[
            xbus,
            point(x=X.block(1), y=compressor.block(0), dx=0.85, dy=-1.0),
            point(x=indexer.block(0), y=compressor.block(0), dx=-0.65, dy=-1.0),
            point(x=indexer.block(0), y=indexer.shape(1/5), dx=-0.65)])

        connect(X.block.right(X.shape(1/2)), qlocal.block.left(), flow, via=[xbus])

        connect(qlocal.block.top(), Q.block.bottom(Q.shape.front(1/2)), flow)
        connect(qlocal.block.right(3/5), Qr.block.left(Qr.shape(1/2)), inactive, via=[
            point(x=qlocal.block(1), y=qlocal.shape(3/5), dx=0.8),
            point(x=qlocal.block(1), y=Qr.shape(1/2), dx=0.8)])
        connect(Qr.block.bottom(Qr.shape(1/2)), indexer.block.top(), inactive)
        connect(qlocal.block.right(1/5), KV_L.block.left(KV_L.shape(1/2)), flow, via=[
            point(x=qlocal.block(1), y=qlocal.shape(1/5), dx=1.6),
            point(x=qlocal.block(1), y=KV_L.shape(1/2), dx=1.6)])
        connect(KV_L.block.bottom(KV_L.shape(1/2)), organize.block.top(1/4), flow)
        # 主 Q 直接跨接注意力模块，不进入 Indexer 或 KV / 索引组织。
        connect(Q.block.right(Q.shape.front(1/2)), attention.block.top(1/4), flow, via=[
            point(x=attention.shape(1/4), y=Q.shape.front(1/2))])

        connect(compressor.block.right(), KVcomp.block.left(KVcomp.shape(1/2)), inactive)
        connect(KVcomp.block.right(KVcomp.shape(1/2)), indexer.block.left(3/5), inactive, via=[
            point(x=KVcomp.block(1), y=KVcomp.shape(1/2), dx=0.65),
            point(x=KVcomp.block(1), y=indexer.shape(3/5), dx=0.65)])
        # Compressor 分到组织模块的第二条支路，此处仍未旋转。
        connect(KVcomp.block.bottom(KVcomp.shape(1/2)), organize.block.bottom(1/3), inactive, via=[
            point(x=KVcomp.shape(1/2), y=organize.block(1), dy=1.0),
            point(x=organize.shape(1/3), y=organize.block(1), dy=1.0)])
        connect(indexer.block.right(), IG.block.left(IG.shape(1/2)), inactive)
        connect(IG.block.right(IG.shape(1/2)), organize.block.left(), flow)
        connect(organize.block.right(), Cwin.block.left(Cwin.shape(1/2)), flow)
        connect(organize.block.right(4/5), Mask.block.left(Mask.shape(1/2)), flow, via=[
            point(x=organize.block(1), y=organize.shape(4/5), dx=0.65),
            point(x=organize.block(1), y=Mask.shape(1/2), dx=0.65)])
        # 两端都取完整 shape 中心轴，直接从长方体右外轮廓水平接入。
        connect(Cwin.shape.right(), attention.block.left(), flow)
        connect(Mask.block.right(Mask.shape(1/2)), attention.block.left(4/5), flow, via=[
            point(x=attention.block(0), y=Mask.shape(1/2), dx=-1.0),
            point(x=attention.block(0), y=attention.shape(4/5), dx=-1.0)])
        connect(attention.block.right(), O.block.left(O.shape(1/2)), flow)
        # 已旋转的完整有效 Global 历史是独立共享输入，不是灰显 KVcomp。
        connect(KV_G.block.right(KV_G.shape(1/2)), organize.block.bottom(2/3), flow, via=[
            point(x=organize.shape(2/3), y=KV_G.shape(1/2))])


if __name__ == "__main__":
    suffix = ".layout-only" if layout_only else ""
    output = Path(__file__).resolve().parents[1] / ".build" / ("layer3_7_attention_pipeline" + suffix)
    paths = drawing.render(output)
    print(f"nodes=15; executing_ops=3; inactive_ops=2; connections={len(drawing.connections)}")
    print(paths["formal"]["png"])
    print(paths["debug"]["png"])
