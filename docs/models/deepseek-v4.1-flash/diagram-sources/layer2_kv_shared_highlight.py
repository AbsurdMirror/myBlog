"""沿用Layer2 §2.4构图，灰显源层已完成的生成路径，突出本层共享输入。"""
from pathlib import Path
import sys
sys.path.insert(0, r"C:/Users/dzx25/Documents/Codex/2026-10-09/github-myblob/work/tensor-dsl-v2")
from tensor_api import Dimension, LineStyle, base, connect, default_dimension_size, diagram, op, point, subgraph, tensor

BS = Dimension(r"$B\times S$", 8)
BScomp = Dimension(r"$B\times S_{\mathrm{comp}}$", 4)
BSGprev = Dimension(r"$B\times S_{G,\mathrm{prev}}$", 8)
BSG = Dimension(r"$B\times S_G$", 16)
BSL = Dimension(r"$B\times S_L$", 8)
BSsource = Dimension(r"$B\times(S_L+S_G)$", 24)
kL = Dimension(r"$k_L$", 8)
k = Dimension(r"$k$", 16)
K = Dimension(r"$K$", 24)

def dimension_size(d):
    return {4:.85, 8:1.1, 16:1.45, 24:1.7, 512:2.15}.get(d, default_dimension_size(d))

def body(n):
    return n.shape.front if n.kind == "tensor" and len(n.data.get("dimensions", ())) >= 3 else n.shape

def right(n, p, gap=.9):
    n.at(p, right=gap)
    n.align_y(body(n)(1/2), body(p)(1/2))

def left(n, p, gap=.9):
    n.at(p, left=gap)
    n.align_y(body(n)(1/2), body(p)(1/2))

def below(n, p, gap=.9):
    n.at(p, down=gap)
    n.align_x(body(n)(1/2), body(p)(1/2))

with diagram(dimension_size=dimension_size) as drawing:
    heading = op(title="Layer 3～7 · Global KV 来源与本层合并", fill=None, border=None)
    base(heading)
    with subgraph("Global KV更新", fill="#F1E8F7", border="#80569A", border_width=1.5) as global_update:
        global_title = op(title="1. Layer 2 已完成的 Global KV 更新（灰显）", fill=None, border=None)
        base(global_title)
        KVcomp = tensor(BScomp, 512, label=r"$KV_{\mathrm{comp}}$", fill="#E5E7EB", border="#969DA3")
        KVcomp.at(global_title, down=.8)
        KVcomp.align_x(KVcomp.block(0), global_title.block(0))
        rope = op(title="PartialRoPE", content=["前448直通 / 后64旋转", r"$2(\operatorname{floor}(p_0/2)+j)$"], fill="#E5E7EB", border="#969DA3")
        right(rope, KVcomp)
        KVrot = tensor(BScomp, 512, label=r"$KV_{\mathrm{rot}}$", fill="#E5E7EB", border="#969DA3")
        right(KVrot, rope)
        quantize = op(title="FP4 量化模拟", content=["每16通道一组", "仍以 BF16 存储"], fill="#E5E7EB", border="#969DA3")
        right(quantize, KVrot)
        KVnew = tensor(BScomp, 512, label=r"$KV_{G,\mathrm{new}}$", fill="#E5E7EB", border="#969DA3")
        right(KVnew, quantize)
        cache_update = op(title="Concat / Cache Update", content=[r"$S_G=S_{G,\mathrm{prev}}+S_{\mathrm{comp}}$", "逻辑有效历史"], fill="#E5E7EB", border="#969DA3")
        right(cache_update, KVnew, 2.0)
        KVcache = tensor(BSGprev, 512, label=r"$KV_{G,\mathrm{cache}}$", fill="#E5E7EB", border="#969DA3")
        below(KVcache, KVnew)
        KVG = tensor(BSG, 512, label=r"$KV_G$", fill="#FFD08A", border="#B96F13", border_width=1)
        right(KVG, cache_update)
        global_share_note = op(title="Layer 2 生成 Global KV", content=["供 Layer 3～7 复用"], fill=None, border=None)
        global_share_note.at(KVG, down=.9)
        global_share_note.align_x(global_share_note.block(1), cache_update.block(1))
    global_update.at(heading, down=.8)
    global_update.align_x(global_update.block(0), heading.block(0))

    with subgraph("统一源与索引", fill="#F1E8F7", border="#80569A", border_width=1.5) as merge:
        data_concat = op(title="KV Concat", content=["序列 dim=1", "Local 在前 / Global 在后"], fill="green")
        base(data_concat)
        data_concat.at(global_update, down=3.5)
        data_concat.align_x(data_concat.block(1), KVG.block(1))
        KV = tensor(BSsource, 512, label=r"$KV$", fill="blue")
        below(KV, data_concat)
        KVL = tensor(BSL, 512, label=r"$KV_L$", fill="blue")
        left(KVL, data_concat)
        merge_title = op(title="2. 统一 KV 源 / 每 Query 索引", fill=None, border=None)
        merge_title.at(data_concat, up=.8)
        merge_title.align_x(merge_title.block(0), global_title.block(0))
        # 左索引轴从标题开始；索引Concat只依赖自身IL，不相对右侧KV算子定位。
        local_config = op(title="Query / Local 布局", content=["绝对位置 / 窗口128", "Prefill / Decode"], fill="yellow")
        local_config.at(merge_title, down=.8)
        local_config.align_x(local_config.block(0), merge_title.block(0))
        local_indices = op(title="生成 Local 索引", content=["因果滑窗 / 环形槽", "无效 −1"], fill="green")
        right(local_indices, local_config)
        IL = tensor(BS, kL, label=r"$I_L$", fill="blue")
        right(IL, local_indices)
        index_concat = op(title="索引 Concat", content=["最后一轴", r"$k_L\le128$", r"$K=k_L+k\le640$"], fill="green")
        right(index_concat, IL)
        IG = tensor(BS, k, label=r"$I_G$", fill="#FFD08A", border="#B96F13", border_width=1)
        below(IG, index_concat)
        I = tensor(BS, K, label=r"$I$", fill="blue")
        right(I, index_concat)
        index_note = op(title="Layer 2 Indexer 生成", content=[r"$k=\min(512,S_G),\ \text{已含 Local 偏移 / 无效 }-1$", "供 Layer 3～7 复用"], fill=None, border=None)
        index_note.at(IG, left=.6)
        index_note.align_y(index_note.block(1), IG.block(1))

    with subgraph("有效Gather", fill="#F1E8F7", border="#80569A", border_width=1.5, match_width=global_update) as gather_stage:
        gather = op(title="按有效索引 Gather", content=[r"$\mathrm{Mask}=(I\ge0)$", "仅有效项读取 / 无效槽屏蔽"], fill="green")
        base(gather)
        gather.at(merge, down=3.3)
        gather.align_x(gather.shape(1/2), I.shape(1/2))
        gather_title = op(title="3. 逻辑 Gather", fill=None, border=None)
        gather_title.at(gather, up=.8)
        gather_title.align_x(gather_title.block(0), global_title.block(0))
        Cwin = tensor(BS, K, 512, label=r"$C_{\mathrm{win}}$", fill="blue")
        Cwin.at(gather, left=2.0)
        Cwin.align_y(Cwin.shape.front(1/2), gather.shape(0))
        Mask = tensor(BS, K, label="Mask", fill="blue")
        Mask.at(gather, left=2.0)
        Mask.align_y(Mask.shape(1/2), gather.shape(4/5))

    flow = LineStyle(width=1.4, color="black")
    inactive = LineStyle(width=1.4, color="#A0A7AE", line="dashed")
    connect(KVcomp.block.right(body(KVcomp)(1/2)), rope.block.left(), inactive)
    connect(rope.block.right(), KVrot.block.left(body(KVrot)(1/2)), inactive)
    connect(KVrot.block.right(body(KVrot)(1/2)), quantize.block.left(), inactive)
    connect(quantize.block.right(), KVnew.block.left(body(KVnew)(1/2)), inactive)
    connect(KVnew.block.top(KVnew.shape(1/2)), cache_update.block.top(), inactive, via=[
        point(x=KVnew.shape(1/2), y=cache_update.block(0), dy=-.8),
        point(x=cache_update.shape(1/2), y=cache_update.block(0), dy=-.8)])
    connect(KVcache.block.right(KVcache.shape(1/2)), cache_update.block.left(), inactive, via=[
        point(x=cache_update.block(0), y=KVcache.shape(1/2), dx=-.8),
        point(x=cache_update.block(0), y=cache_update.shape(1/2), dx=-.8)])
    connect(cache_update.block.right(), KVG.block.left(KVG.shape(1/2)), inactive)
    connect(KVG.block.bottom(KVG.shape(1/2)), data_concat.block.top(), flow, via=[
        point(x=KVG.shape(1/2), y=global_update.block(1), dy=.8),
        point(x=data_concat.shape(1/2), y=global_update.block(1), dy=.8)])
    connect(KVL.block.right(KVL.shape(1/2)), data_concat.block.left(), flow)
    connect(data_concat.block.bottom(), KV.block.top(KV.shape(1/2)), flow)
    connect(local_config.block.right(), local_indices.block.left(), flow)
    connect(local_indices.block.right(), IL.block.left(IL.shape(1/2)), flow)
    connect(IL.block.right(IL.shape(1/2)), index_concat.block.left(), flow)
    connect(IG.block.top(IG.shape(1/2)), index_concat.block.bottom(), flow)
    connect(index_concat.block.right(), I.block.left(I.shape(1/2)), flow)
    connect(KV.block.bottom(KV.shape(1/2)), gather.block.right(), flow, via=[
        point(x=KV.shape(1/2), y=gather.shape(1/2))])
    connect(I.block.bottom(I.shape(1/2)), gather.block.top(), flow)
    connect(gather.block.left(1/2), Cwin.block.right(Cwin.shape.front(1/2)), flow, via=[
        point(x=Cwin.block(1), y=gather.shape(1/2), dx=.6),
        point(x=Cwin.block(1), y=Cwin.shape.front(1/2), dx=.6)])
    connect(gather.block.left(4/5), Mask.block.right(Mask.shape(1/2)), flow)

if __name__ == "__main__":
    paths = drawing.render(Path(__file__).resolve().parents[1] / ".build" / "layer2_kv_shared_highlight")
    for variant in ("formal", "debug"):
        print(paths[variant]["png"])
