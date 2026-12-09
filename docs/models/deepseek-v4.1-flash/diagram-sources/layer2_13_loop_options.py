"""两种 Layer 2–13 结构重复示意；基于项目 tensor_api 绘制。"""
from pathlib import Path
import sys
sys.path.insert(0,r'C:/Users/dzx25/Documents/Codex/2026-10-09/github-myblob/work/tensor-dsl-v2')
from tensor_api import diagram, op, base, connect, point, LineStyle, subgraph

ROOT=Path(__file__).resolve().parents[1]/'.build'
flow=LineStyle(width=1.4,color='#273640')
loop=LineStyle(width=1.7,color='#CB792A')
shared=LineStyle(width=1.4,color='#397FA1',line='dashed')

def right(n,p,gap=1.0):
    n.at(p,right=gap); n.align_y(n.shape(1/2),p.shape(1/2))
def below(n,p,gap=1.0):
    n.at(p,down=gap); n.align_x(n.shape(1/2),p.shape(1/2))
def render_a():
    with diagram() as d:
        title=op(title='Layer 2～13：两重循环结构',fill=None,border=None);base(title)
        group=op(title='外层：选取来源层',content=[r'$i=0,1$',r'$s=2+6i$','依次处理 Layer 2、Layer 8'],fill='#FFE0AD',border='#B96F13')
        group.at(title,down=1.0);group.align_x(group.block(0),title.block(0))
        source=op(title='来源层 Layer s',content=['本层完整计算','Compressor + Indexer','生成 Global KV / 检索索引'],fill='#D6EDCC',border='#334A38')
        right(source,group,2.0)
        repeat=op(title='内层：逐层复用',content=[r'$j=1,2,3,4,5$',r'$\mathrm{Layer}\ (s+j)$','读取本组 Global KV / 索引','本层独立完成计算'],fill='#D6EDCC',border='#334A38')
        right(repeat,source,3.0)
        output=op(title='下一组 / 结束',content=['本组五层执行完成'],fill='#DFEFF7',border='#397FA1')
        right(output,repeat,2.0)
        mapping=op(title='两次外层迭代',content=['第 1 组：Layer 2 → Layer 3～7','第 2 组：Layer 8 → Layer 9～13'],fill='#F1E8F7',border='#80569A')
        mapping.at(group,down=4.1);mapping.align_x(mapping.block(0),group.block(0))
        note=op(title='每层均独立',content=['权重、Q / Local KV 与 Local Cache','循环表示结构重复，实际逐层执行'],fill=None,border=None)
        note.at(mapping,right=2.0);note.align_y(note.shape(1/2),mapping.shape(1/2))
        connect(group.block.right(),source.block.left(),flow)
        connect(source.block.right(),repeat.block.left(),flow)
        connect(repeat.block.right(),output.block.left(),flow)
        connect(repeat.block.bottom(4/5),repeat.block.bottom(1/5),loop,via=[
            point(x=repeat.shape(4/5),y=repeat.block(1),dy=1.15),
            point(x=repeat.shape(1/5),y=repeat.block(1),dy=1.15)])
        inner=op(title='下一层：j + 1',fill=None,border=None)
        inner.at(repeat,down=1.35);inner.align_x(inner.shape(1/2),repeat.shape(1/2))
        connect(output.block.top(1/2),group.block.top(1/2),loop,via=[
            point(x=output.shape(1/2),y=group.block(0),dy=-1.2),
            point(x=group.shape(1/2),y=group.block(0),dy=-1.2)])
        outer=op(title='下一组：i + 1',fill=None,border=None)
        outer.at(source,up=1.4);outer.align_x(outer.shape(1/2),source.shape(1/2))
    return d.render(ROOT/'layer2_13_loop_dsl_a')

def render_b():
    with diagram() as d:
        title=op(title='Layer 2～13：来源层与复用层',fill=None,border=None);base(title)
        first=op(title='Layer 1 输出',fill='#F1E8F7',border='#80569A')
        first.at(title,down=1.2);first.align_x(first.block(0),title.block(0))
        src1=op(title='Layer 2',content=['来源层','生成 Global KV / 索引'],fill='#FFE0AD',border='#B96F13');right(src1,first,1.5)
        sub1=op(title='Layer 3～7',content=['5 个复用层，依次执行','读取 Layer 2 共享结果'],fill='#D6EDCC',border='#334A38');right(sub1,src1,2.0)
        end1=op(title='Layer 7 输出',fill='#DFEFF7',border='#397FA1');right(end1,sub1,1.5)
        src2=op(title='Layer 8',content=['来源层','生成 Global KV / 索引'],fill='#FFE0AD',border='#B96F13')
        below(src2,src1,5.0)
        sub2=op(title='Layer 9～13',content=['5 个复用层，依次执行','读取 Layer 8 共享结果'],fill='#D6EDCC',border='#334A38');right(sub2,src2,2.0)
        end2=op(title='Layer 13 输出',fill='#DFEFF7',border='#397FA1');right(end2,sub2,1.5)
        for a,b in [(first,src1),(src1,sub1),(sub1,end1),(src2,sub2),(sub2,end2)]:connect(a.block.right(),b.block.left(),flow)
        for p in (sub1,sub2):
            connect(p.block.bottom(4/5),p.block.bottom(1/5),loop,via=[
                point(x=p.shape(4/5),y=p.block(1),dy=1.0),
                point(x=p.shape(1/5),y=p.block(1),dy=1.0)])
        connect(end1.block.bottom(),src2.block.left(),loop,via=[
            point(x=end1.shape(1/2),y=first.block(1),dy=3.3),
            point(x=first.shape(1/2),y=first.block(1),dy=3.3),
            point(x=first.shape(1/2),y=src2.shape(1/2))])
        label1=op(title='重复 5 层',fill=None,border=None)
        label1.at(sub1,down=1.2);label1.align_x(label1.shape(1/2),sub1.shape(1/2))
        label2=op(title='重复 5 层',fill=None,border=None)
        label2.at(sub2,down=1.2);label2.align_x(label2.shape(1/2),sub2.shape(1/2))
    return d.render(ROOT/'layer2_13_loop_dsl_b')

if __name__=='__main__':
    for fn in (render_a,render_b):
        result=fn();print(result['formal']['png'])
