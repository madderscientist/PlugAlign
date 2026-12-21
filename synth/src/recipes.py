"""Finite visual recipes; independent of Blender so the design can be audited offline."""
from itertools import product
from functools import lru_cache
import random
import pin_key
from connector_catalog import SPECS

SITES = {}
for kinds, hosts in [
    ('USB-A USB-C HDMI DP VGA DE9', 'pc rack extension'),
    ('RJ45', 'pc rack extension switch wall'),
    ('SFP', 'switch rack pc'),
    ('XLR DIN5', 'rack extension wall'),
    ('NEMA1 NEMA5', 'wall extension strip'),
    ('BS1363 AS3112 T12', 'wall extension'),
    ('Schuko', 'extension'), ('CEE', 'coupler extension')
]:
    for kind in kinds.split():
        SITES[kind] = hosts.split()

# Freeze the 17-family universe *before* adding hosts. In particular USB-A/hub
# and USB-C/hub must not change the 172904 permutation of the 2,128 originals.
HISTORICAL_SITES = {k: tuple(v) for k, v in SITES.items()}
SITES['SFP'][0] = 'optical_switch'
for kind in ('USB-A', 'USB-C'):
    SITES[kind].append('usb_hub')
for kind, spec in SPECS.items():
    SITES[kind] = spec.sites.split()

# Order 0: no indexing feature, so the only meaningful yaw target is zero.
# Order 2: +/-90 would be the half-period; +/-45 is already unambiguous.
SYMMETRY = dict.fromkeys(SITES, 1)
SYMMETRY.update(dict.fromkeys(('USB-C', 'NEMA1', 'Schuko'), 2))
SYMMETRY.update({k: s.symmetry for k, s in SPECS.items()})

MODELS=dict(panda='franka_emika_panda',robotiq='robotiq_2f85',xarm='ufactory_xarm7',
            rby1='rainbow_robotics_rby1',wxai='trossen_wxai',vx300s='trossen_vx300s',
            lite6='ufactory_lite6',aloha='aloha',tiago='pal_tiago')
# TIAGo's source mesh has detached components; retain only for offline inspection.
JAWS=tuple(k for k in MODELS if k!='tiago')
# Y thickness of each supported rectangular grip, including factory grip bands.
THICKNESS={'USB-A':7.6,'USB-C':5.7,'HDMI':9.4,'DP':9.4,'VGA':14,'DE9':14,'RJ45':9,'T12':16}
THICKNESS.update({k: s.thickness for k, s in SPECS.items() if s.thickness is not None})
def thickness(plug,style):
    base=THICKNESS[plug]
    if style=='plain' or plug=='PinKey':return base
    # Overgrip bars sit on the hood, inside any factory bands.
    return (8.8 if plug in ('HDMI','DP') else base)+1.07

def compatible(plug,jaw,axis='x',style='plain'):
    if plug in SPECS:
        if plug in ('SD','MicroSD') and style!='plain':return False
        if axis=='y' and plug not in THICKNESS:return False
        gap=2*SPECS[plug].grip if axis=='x' else thickness(plug,style)
        if plug=='PinKey' and axis=='x':
            gap=pin_key.BOW_THICKNESS[style]
        # Conservative working stroke in mm. Keep the original 17 exceptions
        # below unchanged; a wide EV grip cannot be assigned to narrow jaws.
        lo,hi={'lite6':(0,16.2),'vx300s':(15,74),'panda':(0,80),
               'robotiq':(0,85),'xarm':(0,85),'rby1':(0,80),
               'wxai':(0,60),'aloha':(0,60)}[jaw]
        return lo<=gap<=hi
    if axis=='y':
        if plug not in THICKNESS:return False
        gap=thickness(plug,style)
        if jaw=='lite6':return gap<=16.2
        if jaw=='vx300s':return gap>=15
        return True
    if jaw=='lite6':return plug in ('USB-A','USB-C','RJ45','SFP')
    if jaw=='vx300s':return plug not in ('USB-C','RJ45','SFP')
    return True
FIELDS = ('plug','socket','carrier','plug_style','socket_style','gripper','grasp_axis')
FIXED_A = ('USB-A','USB-A','pc','plain','gasket','robotiq','x')
def historical_site(r):
    # The physical SFP switch was upgraded in place. Keep its insert3k identity.
    if r['socket']=='SFP' and r['carrier']=='optical_switch':
        return 'switch'
    return r['carrier']

def _cohort(r):
    if historical_site(r) in HISTORICAL_SITES.get(r['socket'], ()):
        return 'insert3k'
    return f"{r['plug']}:{r['socket']}:{r['carrier']}"

def _groups(items):
    groups={}
    for r in items:groups.setdefault(_cohort(r),[]).append(r)
    return groups

def historical_partition(items):
    # A new connector or host never moves another cohort's holdout.
    groups=_groups(items)
    result=ordered(groups.pop('insert3k',[]),172904)
    for key,rows in groups.items():result.extend(ordered(rows,'connectors:'+key))
    return result

def recipe_key(r):
    return tuple(historical_site(r) if k=='carrier' else r[k] for k in FIELDS)

@lru_cache(None)
def _test_keys():
    # Partition globally, even for --plug, --gripper and other filtered runs.
    groups=_groups(historical_partition(recipes()))
    return frozenset(recipe_key(r) for rows in groups.values() for r in rows[:max(1,len(rows)//10)])

def mixed_split(pool,split):
    test=_test_keys()
    # FIXED_A was removed from the historical test set for dedicated fixed
    # wrist experiments. Keep it out of mixed, exactly as in insert3k.
    return [r for r in pool if recipe_key(r)!=FIXED_A and
            (recipe_key(r) in test)==(split=='test')]
def recipes(**filters):
    for plug in SITES:
        for socket in ([plug,'NEMA5'] if plug=='NEMA1' else [plug]):
            for choices in product(SITES[socket],('plain','ribbed'),('plain','gasket'),JAWS,('x','y')):
                item=dict(zip(FIELDS,(plug,socket,*choices)))
                if not compatible(plug,item['gripper'],item['grasp_axis'],item['plug_style']):continue
                if all(not v or item[k]==v or (k=='carrier' and historical_site(item)==v)
                       for k,v in filters.items()):
                    yield item

def ordered(pool,seed):
    # Interleave shuffled buckets for even gripper coverage in short runs.
    rng=random.Random(seed)
    buckets=[[r for r in pool if r['gripper']==j] for j in JAWS]
    for b in buckets:rng.shuffle(b)
    result=[]
    while any(buckets):
        rng.shuffle(buckets)
        result.extend(b.pop() for b in buckets if b)
    return result

if __name__=='__main__':
    pool=list(recipes())
    for k in SITES:print(k,', '.join(SITES[k]))
    print(len(pool),'recipes;',len({(r['plug'],r['socket'],r['carrier']) for r in pool}),'mating / mount choices;',JAWS)
