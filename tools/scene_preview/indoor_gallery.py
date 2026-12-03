"""Build and view ten static indoor MuJoCo scenes. No policy or physics rollout."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import threading
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def scenes():
    result = []

    def new(slug, title, description):
        scene = dict(id=slug, title=title, description=description,
                     floor_size=[8, 6], start=[-3, 0], goal=[3, 0], boxes=[])
        result.append(scene)
        return scene

    def box(s, name, center, size, kind="wall", tilt=0):
        s["boxes"].append(dict(name=name, center=center, size=size, kind=kind,
                               pitch_deg=tilt))

    def bar(s, x, y=0, width=2.4, height=.1, depth=.16):
        box(s, f"bar_{len(s['boxes'])}", [x, y, height/2], [depth, width, height], "bar")

    def roof(s, x, y=0, length=1, width=2, clearance=1.2, tilt=0):
        box(s, f"roof_{len(s['boxes'])}", [x, y, clearance+.07],
            [length, width, .14], "roof", tilt)

    s = new("01_serial_bars", "连续地栏", "四道地栏高 4 / 8 / 12 / 8 cm；中心间隔 0.75–1.10 m，两侧可绕行。")
    for x, h, d in [(-1.4,.04,.08),(-.65,.08,.12),(.3,.12,.24),(1.4,.08,.16)]:
        bar(s,x,height=h,depth=d)

    s = new("02_staggered_bars", "错位地栏", "三道地栏左右交错；比较连续跨越和蛇形绕行。")
    for x,y in [(-1.3,-.65),(0,.65),(1.3,-.65)]:
        bar(s,x,y,width=2.3,height=.1)

    s = new("03_narrow_passage", "侧向窄通道", "通道内宽 1.30 m；左右凸块局部压缩至 0.85 m，测试身体侧向余量。")
    for y in [-.75,.75]:
        box(s,f"wall_{y}",[0,y,.95],[4,.2,1.9])
    for x,y in [(-.9,-.425),(.8,.425)]:
        box(s,f"pinch_{x}",[x,y,.75],[.45,.45,1.5])

    s = new("04_variable_ceiling", "变高度低顶", "三个顶棚净空 1.35 / 1.20 / 1.10 m；中间留有短暂抬身区。最低段为挑战样本。")
    for x,c in [(-1.35,1.35),(0,1.2),(1.35,1.1)]:
        roof(s,x,length=.95,clearance=c)
        for y in [-.95,.95]:
            box(s,f"post_{x}_{y}",[x,y,c/2],[.10,.10,c],"post")

    s = new("05_tilted_offset_ceiling", "倾斜或偏置低顶", "第一块顶棚沿前进方向倾斜 10°；第二块向侧面偏置，比较弯腰穿过与侧向绕行。")
    roof(s,-.8,length=1.5,width=2.2,clearance=1.22,tilt=10)
    roof(s,1.1,y=.65,length=1.2,width=2.0,clearance=1.16)
    for x,y,h in [(-.8,-1.05,1.25),(-.8,1.05,1.25),(1.1,1.60,1.24)]:
        box(s,f"post_{x}_{y}",[x,y,h/2],[.1,.1,h],"post")

    s = new("06_three_way_constraint", "三方向同时受限", "地栏高 10 cm、顶棚净空 1.20 m、两侧净宽 1.10 m；需要同时处理脚、躯干和肩宽。")
    bar(s,0,width=1.1)
    roof(s,0,length=1.6,width=1.3)
    for y in [-.65,.65]:
        box(s,f"side_{y}",[0,y,.7],[2.4,.2,1.4])

    s = new("07_furniture_clutter", "家具拥挤区", "高桌、桌腿、椅背和柜体构成真实三维遮挡；桌下净空 1.18 m。")
    roof(s,-.35,y=.35,length=1.6,width=1.8,clearance=1.18)
    for x in [-1,.3]:
        for y in [-.35,1.05]:
            box(s,f"table_leg_{x}_{y}",[x,y,.59],[.10,.10,1.18],"post")
    for x,y in [(1.2,-.65),(-1.6,1.8)]:
        box(s,f"seat_{x}",[x,y,.47],[.5,.55,.1],"furniture")
        box(s,f"back_{x}",[x+.22,y,.8],[.08,.55,.6],"furniture")
        for dx in [-.19,.19]:
            for dy in [-.21,.21]:
                box(s,f"leg_{x}_{dx}_{dy}",[x+dx,y+dy,.22],[.06,.06,.44],"post")
    box(s,"cabinet",[1.15,1.45,.85],[.65,1.0,1.7],"furniture")
    box(s,"low_cabinet",[-.3,-1.8,.48],[1.3,.55,.96],"furniture")

    s = new("08_route_choice", "多路径取舍区", "中路跨 12 cm 地栏；一侧穿 1.18 m 低顶；另一侧开放绕行。起终点相同。")
    for y in [-.65,.65]:
        box(s,f"divider_{y}",[0,y,.8],[2.5,.12,1.6])
    bar(s,0,width=1.18,height=.12,depth=.24)
    roof(s,0,y=1.45,length=2.5,width=1.48,clearance=1.18)
    box(s,"outer_wall",[0,2.25,.8],[2.5,.12,1.6])

    s = new("09_limited_recovery", "恢复空间受限区", "跨过 10 cm 地栏后仅 0.55 m 即遇端墙，需转向侧出口；局部低顶限制恢复站立。")
    bar(s,-.35,width=1.4,height=.1)
    box(s,"end_wall",[.38,0,.9],[.2,1.5,1.8])
    box(s,"approach_side",[-.9,-.8,.7],[2.7,.16,1.4])
    roof(s,-.35,length=1.3,width=1.5,clearance=1.2)
    s["goal"]=[2.5,1.6]

    s = new("10_occlusion_dead_end", "遮挡与死胡同区", "入口朝向机器人的 U 形死胡同，旁边有错位挡墙；需探索侧面出口而非持续朝目标前进。")
    box(s,"u_back",[.8,0,.95],[.18,2.4,1.9])
    for y in [-1.2,1.2]:
        box(s,f"u_arm_{y}",[-.25,y,.95],[2.1,.18,1.9])
    box(s,"occluding_wall",[1.8,1.95,.95],[.18,1.25,1.9])
    return result


COLORS = {"wall": [.38,.53,.66,1], "bar": [1,.49,.15,1],
          "roof": [.24,.70,.65,1], "post": [.3,.37,.44,1],
          "furniture": [.67,.44,.27,1]}


def numbers(xs):
    return " ".join(f"{float(x):.7g}" for x in xs)


def build(output):
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
    from embodied_learning.robots.g1 import CAT_DEFAULT_JOINTS, CAT_JOINT_NAMES

    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(G1_XML.parent / "assets", output / "assets", dirs_exist_ok=True)
    definitions = scenes()
    report = []
    for s in definitions:
        root = ET.parse(G1_XML).getroot()
        root.set("model", s["id"])
        world = root.find("worldbody")
        ET.SubElement(root,"visual")
        visual = root.find("visual")
        ET.SubElement(visual,"global", offwidth="1400",offheight="1000")
        ET.SubElement(visual,"headlight", diffuse=".6 .6 .6", ambient=".4 .4 .4")
        ET.SubElement(world,"light",pos="0 -3 7",dir="0 .3 -1",diffuse=".8 .8 .8")
        ET.SubElement(world,"geom",name="floor",type="box",size="4 3 .05",pos="0 0 -.05",rgba=".88 .90 .92 1")
        for b in s["boxes"]:
            ET.SubElement(world,"geom",name=b["name"],type="box",
                pos=numbers(b["center"]), size=numbers(np.array(b["size"])/2),
                euler=numbers([0, math.radians(b["pitch_deg"]),0]),
                rgba=numbers(COLORS[b["kind"]]))
        for label, color in [("start",".1 .7 .3 1"),("goal",".9 .2 .2 1")]:
            ET.SubElement(world,"site", name=label,type="cylinder",
                pos=numbers([*s[label],.012]),size=".23 .008",rgba=color)
        path = output / (s["id"]+".xml")
        ET.ElementTree(root).write(path)
        m = mujoco.MjModel.from_xml_path(str(path))
        d = mujoco.MjData(m)
        d.qpos[:2] = s["start"]
        for name,value in zip(CAT_JOINT_NAMES,CAT_DEFAULT_JOINTS,strict=True):
            d.qpos[m.jnt_qposadr[m.joint(name).id]]=value
        mujoco.mj_forward(m,d)
        # Place the lowest physical foot geom on the floor (no rollout needed).
        foot_bottom = []
        for i in range(m.ngeom):
            if m.geom_contype[i] and "ankle_roll" in m.body(m.geom_bodyid[i]).name:
                if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
                    foot_bottom.append(d.geom_xpos[i,2] - np.abs(d.geom_xmat[i].reshape(3,3)[2]) @ m.geom_size[i])
                elif m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    foot_bottom.append(d.geom_xpos[i,2] - abs(d.geom_xmat[i].reshape(3,3)[2,2])*m.geom_size[i,1] - m.geom_size[i,0])
        assert foot_bottom, "G1 physical foot geometry missing"
        d.qpos[2] -= min(foot_bottom)
        mujoco.mj_forward(m,d)
        # Check actual robot contact geometry at spawn; floor contacts are allowed.
        bad=[]
        for c in d.contact:
            names=[m.geom(int(g)).name for g in c.geom]
            if c.dist < -1e-5 and any(n in {b['name'] for b in s['boxes']} for n in names):
                bad.append(names)
        assert not bad, (s['id'],bad)
        for point in [s['start'],s['goal']]:
            for b in s['boxes']:
                # Start and goal clearance check in oriented box coordinates.
                angle=math.radians(b['pitch_deg'])
                r=np.array([[math.cos(angle),0,math.sin(angle)],[0,1,0],[-math.sin(angle),0,math.cos(angle)]])
                p=r.T @ (np.array([*point,.8])-b['center'])
                assert not np.all(np.abs(p)<np.array(b['size'])/2+np.array([.25,.25,0])), (s['id'],point)
        ET.SubElement(ET.SubElement(root,"keyframe"),"key",name="preview",qpos=numbers(d.qpos))
        ET.indent(root)
        ET.ElementTree(root).write(path,encoding="unicode")
        report.append(dict(id=s['id'],obstacle_count=len(s['boxes']),spawn_obstacle_contacts=len(bad),robot_base_z=float(d.qpos[2])))
    (output/"scenes.json").write_text(json.dumps(definitions,ensure_ascii=False,indent=2))
    (output/"validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


def load(path):
    m=mujoco.MjModel.from_xml_path(str(path))
    d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,0)
    mujoco.mj_forward(m,d)
    return m,d


def render(output):
    from PIL import Image,ImageDraw,ImageFont
    thumbs=[]
    fontpath=next((p for p in [Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf')] if p.exists()),None)
    font=ImageFont.truetype(str(fontpath),22) if fontpath else ImageFont.load_default()
    for s in json.loads((output/'scenes.json').read_text()):
        m,d=load(output/(s['id']+'.xml'))
        camera=mujoco.MjvCamera()
        camera.lookat[:]=[0,0,.45]
        camera.distance=8.8
        camera.azimuth=135
        camera.elevation=-38
        opt=mujoco.MjvOption()
        opt.geomgroup[3:]=0
        with mujoco.Renderer(m,height=800,width=1100) as renderer:
            renderer.update_scene(d,camera=camera,scene_option=opt)
            im=Image.fromarray(renderer.render())
            im.save(output/(s['id']+'.png'))
            camera.azimuth=90
            camera.elevation=-89
            camera.distance=10
            renderer.update_scene(d,camera=camera,scene_option=opt)
            Image.fromarray(renderer.render()).save(output/(s['id']+'_top.png'))
        tile=Image.new('RGB',(550,435),'#edf1f5')
        tile.paste(im.resize((550,400)),(0,35))
        ImageDraw.Draw(tile).text((12,7),s['id'].replace('_',' '),fill='#203044',font=font)
        thumbs.append(tile)
    sheet=Image.new('RGB',(550*2,435*5),'white')
    for i,tile in enumerate(thumbs):
        sheet.paste(tile,((i%2)*550,(i//2)*435))
    sheet.save(output/'overview.png')
    print('Rendered 10 perspectives, 10 top views and overview.',flush=True)


def serve(output,port):
    import viser
    from mjviser import ViserMujocoScene
    definitions=json.loads((output/'scenes.json').read_text())
    server=viser.ViserServer(host='127.0.0.1',port=port,label='G1 十类室内障碍场景')
    server.scene.set_up_direction('+z')
    selector=server.gui.add_dropdown('场景',options=[f"{s['id'][:2]} · {s['title']}" for s in definitions])
    reset=server.gui.add_button('重置视角')
    top=server.gui.add_button('俯视布局')
    info=server.gui.add_markdown('')
    state={}
    lock=threading.Lock()

    def camera(client,topdown=False):
        client.camera.up_direction=(0,0,1)
        client.camera.position=(0,-.01,10) if topdown else (-6,-7,5.5)
        client.camera.look_at=(0,0,.4)

    def change(_=None):
        with lock:
            s=definitions[selector.options.index(selector.value)]
            server.scene.reset()
            m,d=load(output/(s['id']+'.xml'))
            display=ViserMujocoScene(server,m,1)
            # Preserve the world frame so metric grid and labels match MJCF sites.
            display.camera_tracking_enabled=False
            display.geom_groups_visible=[True,True,True,False,False,False]
            display.update_from_mjdata(d)
            state.update(display=display,model=m,data=d)
            server.scene.add_grid('/metric_grid',width=8,height=6,cell_size=.5,section_size=1,position=(0,0,.003))
            for name,text in [('start','起点 / G1'),('goal','目标')]:
                server.scene.add_label('/'+name,text,position=(*s[name],.08))
            info.content=f"### {s['title']}\n{s['description']}\n\n场地 **8 × 6 m**，网格 **0.5 m**。\n\n橙色：地栏；青绿：低顶；蓝灰：墙；棕色：家具。\n\nG1 为固定姿态尺寸参照。当前为静态几何预览，尚未验证策略通过率。"
            for client in server.get_clients().values():
                camera(client)

    selector.on_update(change)
    reset.on_click(lambda _: [camera(c) for c in server.get_clients().values()])
    top.on_click(lambda _: [camera(c,True) for c in server.get_clients().values()])
    server.on_client_connect(camera)
    change()
    print(f'READY http://127.0.0.1:{port}',flush=True)
    while True:
        time.sleep(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--build',action='store_true')
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--serve',action='store_true')
    parser.add_argument('--port',type=int,default=18765)
    args=parser.parse_args()
    if args.build: build(args.output)
    if args.render: render(args.output)
    if args.serve: serve(args.output,args.port)
