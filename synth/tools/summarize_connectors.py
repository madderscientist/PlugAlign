"""Build an offline, linked acceptance report from the Blender QA artifacts."""
import argparse
from collections import Counter
import csv
from html import escape
import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

from export_qwen import project, verify_row

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE/'src'))
sys.path.insert(0, str(CODE.parent/'train'))
from box_task import target_json
from socket_quad import quad_center
import recipes as r
from direction import DIRECTIONAL, GRASP_SIDE, PLUG_FEATURES
from pose_a2 import ANGLES, PIXELS


BATCHES = [
    ('实验室与常用接口', 'GB2099_CN IEC_C13 IEC_C7 IEC_C5 IEC_C19 XT60 '
     'Anderson Deans_T Phoenix_TB USB-B Micro-USB Mini-USB USB3-MicroB DVI Mini-DP '
     'Mini-HDMI Lightning'),
    ('线束、音视频与工业接口', 'SATA SATA-Power Molex4 ATX24 PCIe8 12VHPWR JST-XH RJ11 '
     'TOSLINK SpeakON BNC LC-Duplex SC-Fiber ST-Fiber '
     'MPO M12 M8 GX16 MIL5015 Mini-DIN S-Video FireWire SCART SD MicroSD FC-Fiber E2000 '
     'USB3-B Micro-HDMI QSFP28 PinKey'),
    ('各国电源、汽车与充电', 'Europlug Type-E Type-L Type-K Type-D Type-H Type-N NEMA-L21 '
     'OBD2 EV-Type2 EV-J1772 EV-CCS EV-GBT EV-CHAdeMO'),
]
FOCUS = [
    ('narrow/GB2099_CN', '排插 · 窄视角'), ('holdout/GB2099_CN', '排插 · 测试集'),
    ('hub/USB-A', 'Hub · USB-A'), ('hub/USB-C', 'Hub · USB-C'), ('switch/RJ45', '交换机'),
]
FOCUS_CARRIERS = {'narrow':'cn_strip', 'holdout':'cn_strip', 'hub':'usb_hub', 'switch':'switch'}
PERIOD = {1:'360°', 2:'180°'}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit_recipes():
    check(all(r.SYMMETRY[k] in PERIOD for k in r.SITES), 'Expected directional connectors only')
    pool = r.historical_partition(r.recipes())
    check(all(x['grasp_axis']=='x' for x in pool if x['plug'] in GRASP_SIDE),
          'Indexed plugs require X closure')
    sets = {s: {r.recipe_key(row) for row in r.mixed_split(pool,s)} for s in ('train','test')}
    train, test = sets['train'], sets['test']
    check(train.isdisjoint(test) and (train | test) == {r.recipe_key(x) for x in pool}-{r.FIXED_A},
          'Leakage or missing recipes')
    check(len(train)+len(test)+1 == len(pool), 'Duplicate recipes')
    # Reproduce the pre-expansion shuffle over the historical sites alone.
    old = r.ordered([x for x in r.recipes() if r.historical_site(x) in
                     r.HISTORICAL_SITES.get(x['socket'],())],172904)
    check(len(old)==2128 and old==pool[:2128], 'Historical order changed')
    check(all(r.recipe_key(x) in (test if i<212 else train)
              for i,x in enumerate(old) if r.recipe_key(x)!=r.FIXED_A), 'Historical split changed')
    for kind in r.SITES:
        for split, keys in sets.items():
            subset = r.mixed_split(r.historical_partition(r.recipes(plug=kind)),split)
            check(subset and {r.recipe_key(x) for x in subset}=={x for x in keys if x[0]==kind},
                  f'Filtered split differs for {kind} / {split}')
    return pool, sets


def check_outputs(out):
    # Iterating over the catalogue alone would silently skip old render folders.
    groups = {'wrist': set(r.SPECS), 'regression': set(r.HISTORICAL_SITES),
              'holdout': set(DIRECTIONAL)}
    for path, _ in FOCUS:
        group, kind = path.split('/')
        groups.setdefault(group, set()).add(kind)
    for group, expected in groups.items():
        found = {p.name for p in (out/group).iterdir() if p.is_dir()}
        check(found == expected, f'{group}: unexpected {sorted(found-expected)}, missing {sorted(expected-found)}')
    expected = {f'{k}.png' for k in r.SPECS} | {'GB2099_CN_wall.png'}
    found = {p.name for p in (out/'pairs').glob('*.png') if p.is_file()}
    check(found == expected, f'pairs: unexpected {sorted(found-expected)}, missing {sorted(expected-found)}')


def inspect(folder, allowed):
    rows = [json.loads(line) for line in (folder/'truth.jsonl').read_text().splitlines()]
    log = (folder/'blender.log').read_text()
    timings = [float(s.split()[-1]) for s in log.splitlines() if s.startswith('TIMING ')]
    check(len(rows)==len(timings)==6 and 'CYCLES OPTIX' in log and 'Blender 5.3.0' in log,
          f'Incomplete render: {folder}')
    check('Traceback' not in log, f'Failed render: {folder}')
    check((folder/'keypoints.jpg').exists(), f'Missing overlay: {folder}')
    images = {f'images/{p.name}' for p in (folder/'images').glob('*.png')}
    check(len(images)==len(rows) and images=={x['image'] for x in rows}, f'Stale or missing images: {folder}')
    meta = sorted((folder/'metadata').glob('row_*.json'), key=lambda p:int(p.stem[4:]))
    check([json.loads(p.read_text()) for p in meta]==rows, f'Metadata differs from truth: {folder}')
    samples = [json.loads(line) for line in (folder/'qwen.jsonl').read_text().splitlines()]
    check(len(samples)==len(rows), f'Wrong action count: {folder}')
    for i, (row, sample) in enumerate(zip(rows, samples)):
        k = row['plug']
        check(row.get('experiment')=='mixed' and row['image']==f'images/{i:06}.png' and
              meta[i].name==f'row_{i}.json', f'Wrong frame or experiment: {folder} / {i}')
        check(k==row['family']==folder.name and r.recipe_key(row) in allowed, f'Wrong recipe: {folder}')
        verify_row(folder,row)
        delta = [end-start for start,end in zip(row['tip_px'],row['target_px'])]
        normalized = [1000*d/size for d,size in zip(delta,row['resolution'])]
        check(math.dist(delta,row['delta_px']) < .005 and math.dist(normalized,row['delta_1000']) < .01,
              f"Displacement differs from keypoints: {folder/row['image']}")
        distance = math.hypot(*delta)
        for field, value, edges in (('pixel_bin',distance,PIXELS), ('angle_bin',abs(row['yaw_deg']),ANGLES)):
            index = row[field]
            check(type(index) is int and 0 <= index < len(edges)-1 and edges[index] <= value < edges[index+1],
                  f"Wrong {field} for {value:g}: {folder/row['image']}")
        label = sample['meta']
        check(sample['image']==row['image'] and sample['target']==target_json(label) and
              all(label[key]==row[key] for key in ('tip_px','target_px','resolution','yaw_deg')) and
              math.dist(quad_center(label['socket_quad_px']),row['target_px']) < .005,
              f"Box label differs from truth: {folder/row['image']}")
        check(row['resolution']==[640,480] and row['symmetry_order']==r.SYMMETRY[k], str(folder))
        if row['carrier']=='cn_strip':
            check(len(row['other_socket_centers_mm'])+row.get('occupied_neighbors',0)==5, 'Missing adjacent CN groups')
        if row['carrier']=='usb_hub' and k in ('USB-A','USB-C'):
            check(len(row['other_socket_centers_mm'])+row.get('occupied_neighbors',0)==4, 'Missing adjacent USB ports')
        if k in r.SPECS:
            check(abs(row['grasp_height_mm']-r.SPECS[k].grasp_z)<1e-4, f'Grip height: {k}')
    return rows, sum(timings)


def metrics(rows):
    def tilt(row):
        px, py = row['tip_px']
        gx, gy = project(row,0,0,1)
        return abs(math.degrees(math.atan2(px-gx,py-gy)))
    features = [row['direction'] for row in rows if row['plug'] in DIRECTIONAL]
    return dict(frames=len(rows), modes=dict(Counter(row['view_mode'] for row in rows)),
                direction_checked=len(features), both_features=sum('plug' in x for x in features),
                max_tip_px=max(math.dist(project(x,0,0),x['tip_px']) for x in rows),
                max_target_px=max(math.dist(project(x,*x['xy_mm']),x['target_px']) for x in rows),
                min_rim=min(x['visible_rim'] for x in rows), max_tilt_deg=max(map(tilt,rows)),
                min_gap_rows=min(x['gap_rows'] for x in rows),
                multi_port=sum(bool(x['other_socket_centers_mm']) for x in rows))


def collect(out):
    check_outputs(out)
    pool, splits = audit_recipes()
    counts = {s:Counter(key[0] for key in keys) for s,keys in splits.items()}
    geometry = json.loads((out/'meshes.json').read_text())
    grips = json.loads((out/'grips.json').read_text())
    # Both the original added-family audit and the expanded all-family runs.
    checked = {x['plug'] for x in geometry}
    check(checked in (set(r.SITES),set(r.SPECS)), 'Missing mesh families')
    pairs = {(k,site) for k in checked for site in (r.SITES[k] if k=='GB2099_CN' else (None,))}
    check(len(geometry)==len(pairs) and all(not x['errors'] for x in geometry) and
          {(x['plug'],x['site']) for x in geometry}==pairs, 'Mesh audit failed')
    mounts = {(x['plug'],m['carrier'],m['style']) for x in geometry for m in x.get('mounts',[])}
    check(mounts=={(k,host,s) for k in checked for host in r.SITES[k] for s in ('plain','gasket')},
          'Missing carrier checks; run check_connector_meshes.py with --mounts')
    axes = ('plug','plug_style','grasp_axis','gripper')
    grip_key = lambda x: tuple(x[k] for k in axes)
    grip_families = {x['plug'] for x in grips}
    check(grip_families in (set(r.SITES),set(r.SPECS)), 'Missing grip families')
    expected_grips = {grip_key(x) for x in pool if x['plug'] in grip_families}
    check(len(grips)==len(expected_grips) and not any('error' in x for x in grips) and
          {grip_key(x) for x in grips}==expected_grips, 'Grip audit failed')
    catalogue = {k:i for i,(_,items) in enumerate(BATCHES,1) for k in items.split()}
    check(catalogue.keys()==r.SPECS.keys(), 'Update the batch manifest')
    direction_rows, holdout_images = [], {}
    for k in sorted(DIRECTIONAL):
        path = out/'holdout'/k
        rows, _ = inspect(path, splits['test'])
        check(all(x['view_mode']=='narrow' for x in rows), f'Expected narrow test views: {path}')
        check(len({x['scene_start'] for x in rows}) > 1, f'Expected multiple test scenes: {path}')
        holdout_images[k] = f"holdout/{k}/{rows[3]['image']}"
        direction_rows.extend(rows)
    table, new, old, focus = [], [], [], []
    for k,batch in catalogue.items():
        path = out/'wrist'/k
        rows, seconds = inspect(path, splits['train'])
        check({x['view_mode'] for x in rows}=={'standard','narrow'}, str(path))
        elapsed = float((path/'elapsed.txt').read_text())
        spec = r.SPECS[k]
        measurement = metrics(rows)
        table.append(dict(batch=batch, plug=k, reference=spec.ref,
                          carriers=spec.sites, rendered=' '.join(sorted({x['carrier'] for x in rows})),
                          period=PERIOD[spec.symmetry], train=counts['train'][k], test=counts['test'][k],
                          grips=sum(x['plug']==k for x in grips), grip_x_mm=2*spec.grip,
                          grip_y_mm=spec.thickness, grasp_z_mm=spec.grasp_z, cable_end_mm=spec.end,
                          wrist_y_sign=GRASP_SIDE.get(k), plug_feature_required=k in PLUG_FEATURES,
                          render_s=round(seconds,3), process_s=elapsed,
                          max_error_px=round(max(measurement['max_tip_px'],measurement['max_target_px']),7),
                          keypoints=f'wrist/{k}/keypoints.jpg', pair=f'pairs/{k}.png',
                          raw_image=f"wrist/{k}/{rows[3]['image']}", holdout_image=holdout_images.get(k,'')))
        new.extend(rows)
    for k in r.HISTORICAL_SITES:
        rows, _ = inspect(out/'regression'/k, splits['train'])
        check({x['view_mode'] for x in rows}=={'standard','narrow'}, k)
        old.extend(rows)
    for name, _ in FOCUS:
        group = name.split('/')[0]
        rows, _ = inspect(out/name,splits['test' if group=='holdout' else 'train'])
        check(all(x['carrier']==FOCUS_CARRIERS[group] for x in rows), f'Wrong carrier: {name}')
        if group=='narrow':
            check(all(x['view_mode']=='narrow' for x in rows), f'Expected narrow views: {name}')
        focus.extend(rows)
    stats = dict(recipes=len(pool), train=len(splits['train']), test=len(splits['test']),
                 reserved=1, overlap=0, pairs=len(geometry), grips=len(grips),
                 mounts=len(mounts), leads=sum(x['checked_leads'] for x in grips),
                 render_s=round(sum(x['render_s'] for x in table),3),
                 process_s=round(sum(x['process_s'] for x in table),4),
                 new=metrics(new), old=metrics(old), focus=metrics(focus),
                 direction_holdout=metrics(direction_rows), all=metrics(new+old+focus+direction_rows))
    return table, stats


def plates(out, table):
    # Pairs in one tile have a common scale. Scale varies between tiles.
    font = ImageFont.truetype('DejaVuSans-Bold.ttf',20)
    small = ImageFont.truetype('DejaVuSans.ttf',15)
    links = []
    for batch in (1,2,3):
        group = [x for x in table if x['batch']==batch]
        for first in range(0,len(group),20):
            subset = group[first:first+20]
            plate = Image.new('RGB',(4*496,math.ceil(len(subset)/4)*289),'#112437')
            d = ImageDraw.Draw(plate)
            for i,x in enumerate(subset):
                left, top = i%4*496+8, i//4*289+8
                with Image.open(out/x['pair']) as im:
                    plate.paste(im.convert('RGB').resize((480,240), Image.LANCZOS),(left,top))
                d.text((left+4,top+245),x['plug'],font=font,fill='white')
                d.text((left+472,top+249),f"{x['grips']} grips   /   {x['train']+x['test']} recipes",
                       font=small,fill='#a7dad4',anchor='rt')
            name=f"catalog-{batch}-{first//20+1}.jpg"
            plate.save(out/name,quality=94,subsampling=0)
            links.append((name,f"第 {batch} 批 · {first+1}–{first+len(subset)}"))
    return links


def anchors(links):
    return ' '.join(f'<a href="{path}">{escape(label)}</a>' for path,label in links)


def write_report(out, table, stats, pages):
    with (out/'catalog.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
    new, total = stats['new'], stats['all']
    count = new['frames']
    title = '腕部相机 · 插接资产验收'
    sides = []
    for sign, label in ((1,'+Y'), (-1,'−Y')):
        kinds = sorted(k for k,side in GRASP_SIDE.items() if side==sign)
        if kinds:
            sides.append(f"{'、'.join(kinds)} 从 {label} 侧拍摄。")
    intro = [
        f"{len(r.SITES)} 类插头，共 {total['frames']} 张腕图。新增 {len(table)} 类 {count} 张，"
        f"原有 {len(r.HISTORICAL_SITES)} 类回归 {stats['old']['frames']} 张，"
        f"多口专项 {stats['focus']['frames']} 张，窄视角方向测试 {stats['direction_holdout']['frames']} 张。",
        f"{len(DIRECTIONAL)} 类易遮挡接口各取 6 张训练图和 6 张窄视角测试图。"
        f"{total['direction_checked']} 张都能看到两根夹指和母座定位结构。"
        f"其中 {len(PLUG_FEATURES)} 类 {total['both_features']} 张还要求插头定位件直接可见。"
        f"其余 {len(DIRECTIONAL-PLUG_FEATURES)} 类用固定夹持方向确定插头朝向。",
    ]
    checks = [
        f"{len(GRASP_SIDE)} 类沿插头局部 X 轴闭合夹爪，并固定腕相机所在的一侧。"
        "实机夹取也需要固定键位相对夹爪的朝向，反向夹持会造成 180° 的歧义。"
        + ''.join(sides),
        "单向键位的周期为 360°。BNC 的两个相对卡口与其他二重对称接口按 180° 等效处理。"
        "两类均在 ±45° 内采样。",
        "叠图的绿圆和红十字分别标出插头接触轴心和匹配孔组轴心在 z=0 的投影。"
        f"最大重投影误差分别为 {total['max_tip_px']:.7f} 和 {total['max_target_px']:.7f} px。"
        f"最大图像倾角为 {total['max_tilt_deg']:.3f}°。新增类最低可见孔沿比例为 {new['min_rim']:.1%}。"
        f"{total['multi_port']} 张含同型邻孔，均在接触平面和像平面核对了最近孔。",
        f"共 {stats['recipes']:,} 条配方，训练 {stats['train']:,} 条，测试 {stats['test']:,} 条，"
        f"固定实验保留 {stats['reserved']} 条，训练与测试重叠 {stats['overlap']} 条。"
        "表格列出新增类别。原有 USB-A/C 另增 116 条 Hub 配方。",
        f"新增类检查了 {stats['grips']:,} 种夹持、{stats['leads']:,} 个出线实例、"
        f"{stats['mounts']} 种载体与外观组合和 {stats['pairs']} 对装配。国产排插和墙插分别检查。"
        "静态轴向装配检查位置为止挡前 0.1 mm。",
        f"Blender 5.3.0 · Cycles OptiX · RTX 4090 · 16 samples · 640×480。"
        f"新增类训练图中标准视角 {new['modes']['standard']} 张，窄视角 {new['modes']['narrow']} 张。"
        f"渲染调用合计 {stats['render_s']:.2f} s（{count/stats['render_s']:.2f} 图/s），"
        f"逐类进程累计 {stats['process_s']:.2f} s（{count/stats['process_s']:.2f} 图/s，含启动、构建和取景）。"
        "表内秒数为每组六帧之和，包含并行进程的重叠时间。",
    ]
    examples = [
        ('EV-J1772', '银色锁钩与母座右侧的矩形锁孔'),
        ('EV-CHAdeMO', '释放杆下方的轴向槽与母座右侧的导向块'),
    ]
    raw = {x['plug']: x['raw_image'] for x in table}
    links = [('catalog.csv','CSV'),('metrics.json','指标'),('meshes.json','网格与装配'),
             ('grips.json','夹持记录'),('pairs/GB2099_CN_wall.png','国产墙插'),*pages]
    focus = [(path+'/keypoints.jpg',title) for path,title in FOCUS]
    direction = [(f'holdout/{k}/images/',f'{k} 测试原图') for k in sorted(DIRECTIONAL)]
    legacy = [(f'regression/{k}/keypoints.jpg',k) for k in r.HISTORICAL_SITES]
    for k in sorted(DIRECTIONAL & r.HISTORICAL_SITES.keys()):
        legacy.extend([(f'regression/{k}/images/',f'{k} 回归原图'), (f'holdout/{k}/keypoints.jpg',f'{k} 测试叠图')])
    headers = ['批次','类别','支持载体','本次取景','旋转周期','训练','测试','夹持数','渲染 s','进程 s','验收图']
    md = [f'# {title}',*intro,
          ' · '.join(f'[{k} 原图 · {caption}]({raw[k]})' for k,caption in examples),
          *checks]
    for targets in (links,focus,direction,legacy):
        md.append(' · '.join(f'[{label}]({path})' for path,label in targets))
    md.append('| '+' | '.join(headers)+' |\n|'+'---|'*len(headers))
    rows = []
    for x in table:
        k = x['plug']
        fields = [x['batch'],k,x['carriers'],x['rendered'],x['period'],x['train'],x['test'],
                  x['grips'],f"{x['render_s']:.3f}",f"{x['process_s']:.2f}"]
        assets = [(x['pair'],'端面'),(x['keypoints'],'腕部'),(f'wrist/{k}/images/','原图'),
                  (f'wrist/{k}/truth.jsonl','真值')]
        if x['holdout_image']:
            assets.extend([(x['raw_image'],'训练原片'), (x['holdout_image'],'测试原片'),
                           (f'holdout/{k}/keypoints.jpg','测试叠图')])
        md[-1]+='\n| '+' | '.join(map(str,fields))+' | '+' · '.join(
            f'[{label}]({path})' for path,label in assets)+' |'
        rows.append('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in fields)
                    +'<td>'+anchors(assets)+'</td></tr>')
    (out/'summary.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')
    report = HTML.replace('@title',title).replace('@intro',''.join(f'<p>{p}</p>' for p in intro))
    report = report.replace('@checks',''.join(f'<p>{p}</p>' for p in checks))
    report = report.replace('@examples',''.join(
        f'<figure><a href="{raw[k]}"><img src="{raw[k]}" alt="{k} 腕图"></a>'
        f'<figcaption><strong>{k}</strong>　{caption}</figcaption></figure>' for k,caption in examples))
    report = report.replace('@features',anchors(links)).replace('@legacy',anchors(legacy))
    report = report.replace('@focus',anchors(focus)).replace('@direction',anchors(direction))
    report = report.replace('@rows',''.join(rows))
    report = report.replace('@columns',''.join(f'<th>{v}</th>' for v in headers))
    (out/'index.html').write_text(report,encoding='utf8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=CODE/'output/connector_review')
    out = p.parse_args().out
    table, stats = collect(out)
    write_report(out, table, stats, plates(out, table))
    print(json.dumps(stats,indent=2))


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@title</title>
<style>
body{margin:0;background:#f4f6f8;color:#172e3e;font:15px/1.65 Inter,"Noto Sans CJK SC",system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:2vw}h1{margin:0;font-size:30px}
p{margin:10px 0}a{color:#025f74;text-underline-offset:3px;white-space:nowrap}
nav a,details a{display:inline-block;margin:4px 8px 4px 0}summary{cursor:pointer}
section{background:white;padding:14px 24px;border-radius:12px;margin:15px 0}
.photo{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;align-items:center}
figure{margin:0}figcaption{padding:8px 0 0;font-size:14px}details{margin:7px 0}
img{width:100%;height:auto;border-radius:8px;vertical-align:middle}
input{padding:10px 14px;border-radius:8px;border:1px solid #9bb3bf;max-width:90%;width:340px}
#list{max-height:73vh;overflow:auto;margin-top:12px;border-radius:10px}
table{font-size:14px;background:white;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th{background:#163347;color:white;position:sticky;top:0;white-space:nowrap}
th,td{padding:9px;text-align:left}td:first-child{text-align:center;color:#5d7285}
td:nth-child(2){font-weight:650;white-space:nowrap}td:last-child{min-width:112px}
tr:nth-child(even){background:#e9eff3}tr:hover{background:#d2edea}
@media(max-width:750px){.photo{grid-template-columns:1fr}h1{font-size:23px}section{padding:10px}}
</style>
<main>
<h1>@title</h1>
@intro
<div class="photo">@examples</div>
<section><nav>@features</nav>
<details><summary>定向夹持规则与验收数据</summary>@checks</details>
<details><summary>方向专项 · 窄视角测试原图</summary>@direction</details>
<details><summary>多口专项 · 国产插座、Hub 和交换机</summary>
<nav>@focus</nav>
<div class="photo">
 <a href="pairs/GB2099_CN.png"><img src="pairs/GB2099_CN.png" alt="国产公头与六位白色排插"></a>
 <a href="wrist/GB2099_CN/keypoints.jpg"><img src="wrist/GB2099_CN/keypoints.jpg" alt="国产排插与墙插腕部验收"></a>
</div></details>
<details><summary>原有类别 · 六图回归</summary>@legacy</details></section>
<input type="search" id="query" placeholder="搜索名称、载体或旋转周期" aria-label="筛选资产">
<span id="count" aria-live="polite"></span>
<div id="list"><table><thead><tr>@columns</tr></thead><tbody>@rows</tbody></table></div>
</main>
<script>
const q=document.getElementById('query'), rows=Array.from(document.querySelectorAll('tbody tr'));
function filter(){
 const term=q.value.trim().toLowerCase();
 rows.forEach(t=>t.hidden=!t.textContent.toLowerCase().includes(term));
 document.getElementById('count').textContent='　'+rows.filter(t=>!t.hidden).length+' 类';
}
q.addEventListener('input',filter);filter();
</script></html>"""


if __name__ == '__main__':
    main()
