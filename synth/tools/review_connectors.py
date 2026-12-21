"""Render each requested family separately; export, verify and lay out wrist views."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image, ImageDraw, ImageFont

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
import recipes


def overlay(folder, rows):
    page = Image.new('RGB', (3*640, ((len(rows)+2)//3)*508), '#162331')
    font = ImageFont.truetype('DejaVuSans.ttf', 16)
    for i, row in enumerate(rows):
        pic = Image.open(folder/row['image']).convert('RGB')
        d = ImageDraw.Draw(pic)
        x, y = row['tip_px']
        for color, w in [('#062715', 4), ('#17ff79', 2)]:
            d.ellipse((x-10, y-10, x+10, y+10), outline=color, width=w)
        x, y = row['target_px']
        for color, w in [('#350500', 4), ('#ff352a', 2)]:
            d.line((x-11, y, x+11, y), fill=color, width=w)
            d.line((x, y-11, x, y+11), fill=color, width=w)
        x, y = (i%3)*640, (i//3)*508
        page.paste(pic,(x,y))
        label = ('{plug}    {carrier}    {gripper} / {grasp_axis}    {view_mode}'
                 '    yaw {yaw_deg:+.1f}°').format(**row)
        if row.get('total_neighbors'):
            label += '    {occupied_neighbors}/{total_neighbors}    az {gap_offset_deg:+.1f}°'.format(**row)
        ImageDraw.Draw(page).text((x+10, y+483), label, font=font, fill='white')
    page.save(folder/'keypoints.jpg', quality=96, subsampling=0)


def review(args, kind):
    folder = args.out / kind
    count = 12 if args.dense else 6
    # Two three-frame scenes. Cover both lens modes on each lock and
    # both bows in the default training review, independently of production.
    key_review = (kind == 'PinKey' and args.split == 'train' and
                  not any((args.fixed_scene, args.carrier, args.plug_style,
                           args.grasp_axis, args.view, os.getenv('INSERT_JOB_SEED'))))
    if not args.existing:
        folder.mkdir(parents=True,exist_ok=False)  # never accept stale PNGs
        cmd = [args.blender, '-b', '-t', '6', '--python-exit-code', '1',
               '-P', CODE/'src/devices.py', '--', '--mixed', '--split', args.split,
               '--optix', '--plug', kind, '--count', str(count), '--views-per-scene', '1' if args.dense else '3',
               '--samples', '16', '--out', folder]
        if args.dense:cmd.append('--dense')
        if args.fixed_scene:cmd.append('--fixed-scene')
        for opt in ('carrier','grasp_axis','plug_style','view'):
            value=getattr(args,opt)
            if value:cmd.extend(['--'+opt.replace('_','-'),value])
        started = time.monotonic()
        env = dict(os.environ, INSERT_JOB_SEED='PinKey:review') if key_review else None
        with (folder/'blender.log').open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
        (folder/'elapsed.txt').write_text(f'{time.monotonic()-started:.4f}\n')
    subprocess.run([sys.executable, CODE/'tools/export_qwen.py', folder, '--verify'], check=True)
    rows = [json.loads(line) for line in (folder/'truth.jsonl').read_text().splitlines()]
    if args.dense and any(not r['total_neighbors'] or
                          not .5 <= r['occupied_neighbors']/r['total_neighbors'] <= .8 for r in rows):
        raise ValueError(f'Expected 50–80% occupied neighbors in {folder}')
    if len(rows)!=count or any(r['plug']!=kind for r in rows):
        raise ValueError(f'Wrong family/count in {folder}')
    modes={args.view} if args.view else {'standard','narrow'}
    if {r['view_mode'] for r in rows}!=modes:
        raise ValueError(f'Missing camera mode: {kind}')
    if key_review:
        expected = {(site, view) for site in recipes.SITES[kind] for view in modes}
        if ({(r['carrier'], r['view_mode']) for r in rows} != expected or
                {r['plug_style'] for r in rows} != {'plain','ribbed'}):
            raise ValueError('Incomplete lock, bow or lens coverage')
    if any(r[key]!=getattr(args,key) for r in rows for key in ('plug_style','grasp_axis','carrier')
           if getattr(args,key)):
        raise ValueError(f'Recipe filter not respected: {kind}')
    overlay(folder,rows)
    print(kind, 'OK', sorted({r['carrier'] for r in rows}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('families',nargs='*')
    p.add_argument('--blender',type=Path,default=CODE.parent/'.cache/blender/blender-5.3.0-linux-x64/blender')
    p.add_argument('--out',type=Path,default=CODE/'output/connector_review/wrist')
    p.add_argument('--carrier')
    p.add_argument('--split',choices=('train','test'),default='train')
    p.add_argument('--fixed-scene',action='store_true')
    p.add_argument('--view',choices=('standard','narrow'))
    p.add_argument('--grasp-axis',choices=('x','y'))
    p.add_argument('--plug-style',choices=('plain','ribbed'))
    p.add_argument('--dense',action='store_true',help='Check 12 crowded views on a multi-port carrier')
    p.add_argument('--existing',action='store_true',help='Only verify and annotate existing renders')
    args = p.parse_args()
    failed = []
    for k in args.families or recipes.SPECS:
        if k not in recipes.SITES:p.error(f'Unknown connector {k}')
        try:
            review(args,k)
        except (ValueError,subprocess.CalledProcessError,FileExistsError) as exc:
            print(k,exc,flush=True)
            failed.append(k)
    if failed:sys.exit('Failed: '+' '.join(failed))


if __name__=='__main__':
    main()
