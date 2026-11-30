"""Render saved physics states without changing the recorded trajectory."""
from pathlib import Path
import argparse
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from stair_sequence import V2Sim


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--terrain',required=True)
    args=parser.parse_args()
    out=Path(__file__).resolve().parents[1]/'results'
    data=np.load(out/f'A4_validated_{args.terrain}.npz')
    sim=V2Sim(terrain='stairs_'+args.terrain)
    nq=int(data['nq'])
    measured=data['measurements']
    try:
        font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    except OSError:
        font=ImageFont.load_default()
    with imageio.get_writer(str(out/f'A4_validated_{args.terrain}.mp4'),fps=25,quality=8) as writer:
        for i,state in enumerate(data['frames']):
            sim.data.qpos[:]=state[:nq]
            sim.data.qvel[:]=state[nq:]
            mujoco.mj_forward(sim.model,sim.data)
            pixels=np.concatenate([sim.render(camera='side',width=640,height=480),sim.render(camera='iso',width=640,height=480)],axis=1)
            frame=Image.fromarray(pixels)
            draw=ImageDraw.Draw(frame)
            row=measured[min(20*i,len(measured)-1)]
            phase=min(row[1],119.999)%40
            stage=('K0: settle' if phase<1 else 'K1a: raise body' if phase<5 else 'K1b: transfer body' if phase<11 else 'K1c: establish body support' if phase<15 else 'K2: left wheel climbs' if phase<23 else 'K3: right wheel climbs' if phase<30 else 'K4: align and recover')
            paused=i>0 and abs(row[1]-measured[min(20*(i-1),len(measured)-1),1])<1e-6
            draw.rectangle((0,0,1280,62),fill=(245,245,245))
            draw.text((15,8),f'Stairs {args.terrain.replace("_"," / ")} mm | Time {row[0]:.1f} s | Level {min(int(row[1]//40)+1,3)} | {"HOLD" if paused else stage}',fill=(0,0,0),font=font)
            if len(row)>=25:
                draw.text((15,34),f'Pitch {row[22]:+.2f} deg | Roll {row[23]:+.2f} deg | Applied wheel torque {row[6]:.2f} / {row[7]:.2f} Nm | Recorded force-driven simulation',fill=(0,0,0),font=font)
            writer.append_data(np.asarray(frame))
            if i%500==0:
                print(args.terrain,i,len(data['frames']),flush=True)
        frame.save(out/f'A4_validated_{args.terrain}_final.png')


if __name__=='__main__':
    main()
