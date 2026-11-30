"""Export nominal joint and wheel targets for the first stair cycle."""
from pathlib import Path
import csv
import numpy as np
from stair_sequence import V2Sim
from planner import reference

out=Path(__file__).resolve().parents[1]/'results/A4_keyframes.csv'
with out.open('w',encoding='utf-8-sig',newline='') as handle:
    writer=csv.writer(handle)
    writer.writerow(['terrain_mm','phase','sequence_time_s','L_B_deg','L_C_deg','R_B_deg','R_C_deg','wheel_L_x_from_nose_m','wheel_L_z_from_lower_tread_m','wheel_R_x_from_nose_m','wheel_R_z_from_lower_tread_m'])
    for label,h,tread in [('150_300',.15,.30),('170_280',.17,.28)]:
        sim=V2Sim(terrain='stairs_'+label)
        for phase,time in [('K0',0),('K1a',5),('K1b',10),('K1c',14),('body_support_confirmed',15),('K2',21),('K3',29),('K4',37)]:
            q,wheels=reference(sim,time,h,tread)
            writer.writerow([label,phase,time,*np.degrees(q),*np.asarray(wheels).reshape(-1)])
print(out)
