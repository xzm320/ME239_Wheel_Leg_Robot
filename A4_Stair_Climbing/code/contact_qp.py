"""Static equilibrium with unilateral Coulomb contacts and actuator limits."""
import numpy as np
import scipy.sparse as sparse
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError
import mujoco
import osqp


def contacts(sim):
    m,d=sim.model,sim.data
    records=[]
    for c in d.contact:
        b1,b2=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
        if (b1==0)==(b2==0):
            continue
        body=int(b1 or b2)
        sign=-1 if b1 else 1
        frame=sign*np.asarray(c.frame).reshape(3,3).T
        jac=np.zeros((3,m.nv))
        mujoco.mj_jac(m,d,jac,None,c.pos,body)
        records.append((np.array(c.pos),frame,jac,float(c.friction[0])))
    return records


def support_margin(sim, records):
    if not records:
        return 0.0
    points=np.unique(np.array([r[0][:2] for r in records]),axis=0)
    mass=sim.model.body_mass
    com=(mass[:,None]*sim.data.xipos).sum(axis=0)/mass.sum()
    try:
        hull=ConvexHull(points)
    except QhullError:
        # A point/line has no positive interior margin. Preserve negative
        # distance outside it instead of reporting zero for every COM position.
        if len(points)==1:
            return -float(np.linalg.norm(com[:2]-points[0]))
        separation=np.sum((points[:,None]-points[None,:])**2,axis=2)
        i,j=np.unravel_index(np.argmax(separation),separation.shape)
        segment=points[j]-points[i]
        fraction=np.clip(np.dot(com[:2]-points[i],segment)/np.dot(segment,segment),0,1)
        return -float(np.linalg.norm(com[:2]-(points[i]+fraction*segment)))
    eq=hull.equations
    return float(np.min(-(eq[:,:2]@com[:2]+eq[:,2])/np.linalg.norm(eq[:,:2],axis=1)))


def solve(sim, facets=4):
    m,d=sim.model,sim.data
    rec=contacts(sim)
    nc=len(rec)
    if not nc:
        return dict(feasible=False,status='no contacts',margin=0.0)
    eq_jac=np.asarray(d.efc_J).reshape(d.nefc,m.nv)[np.asarray(d.efc_type)==int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)]
    nlam=len(eq_jac)
    n=3*nc+6+nlam
    balance=np.zeros((m.nv,n))
    for i,(_,frame,jac,mu) in enumerate(rec):
        balance[:,3*i:3*i+3]=jac.T@frame
    # All six actuators are direct joint motors with unit gears.
    dofs=np.r_[sim.hip_dadr,sim.wheel_dadr]
    balance[dofs,3*nc+np.arange(6)]=1
    balance[:,3*nc+6:]=eq_jac.T
    inequalities=[]; lower=[]; upper=[]
    for i,(_,_,_,mu) in enumerate(rec):
        normal=np.zeros(n); normal[3*i]=1
        inequalities.append(normal); lower.append(0); upper.append(np.inf)
        # Inscribed friction pyramid guarantees the circular cone bound.
        if facets==4:
            for axis in (1,2):
                for sign in (-1,1):
                    row=np.zeros(n); row[3*i]=-mu/np.sqrt(2); row[3*i+axis]=sign
                    inequalities.append(row); lower.append(-np.inf); upper.append(0)
        else:
            for angle in np.arange(facets)*2*np.pi/facets:
                row=np.zeros(n); row[3*i]=-mu*np.cos(np.pi/facets)
                row[3*i+1]=np.cos(angle); row[3*i+2]=np.sin(angle)
                inequalities.append(row); lower.append(-np.inf); upper.append(0)
    for j,limit in enumerate([18]*4+[22]*2):
        row=np.zeros(n); row[3*nc+j]=1
        inequalities.append(row); lower.append(-limit); upper.append(limit)
    weights=np.r_[np.ones(3*nc)*.001,np.ones(6),np.ones(nlam)*1e-7]
    A=sparse.csc_matrix(np.vstack([balance,inequalities]))
    solver=osqp.OSQP()
    solver.setup(P=sparse.diags(weights,format='csc'),q=np.zeros(n),A=A,
                 l=np.r_[d.qfrc_bias,lower],u=np.r_[d.qfrc_bias,upper],verbose=False,
                 eps_abs=1e-5,eps_rel=1e-5,max_iter=10000,polishing=True)
    result=solver.solve()
    if result.info.status_val==7 and facets>4:
        solver.update_settings(max_iter=100000)
        result=solver.solve()
    valid=result.info.status_val in (1,2)
    output=dict(feasible=valid,status=result.info.status,margin=support_margin(sim,rec),contact_count=nc)
    solution=result.x
    if not valid and facets>4:
        # Independently distinguish infeasibility from a poorly conditioned QP.
        constraints=np.array(inequalities)
        low,high=np.array(lower),np.array(upper)
        finite_low,finite_high=np.isfinite(low),np.isfinite(high)
        objective=np.zeros(n)
        objective[np.arange(nc)*3]=1
        fallback=linprog(objective,
            A_ub=np.vstack([constraints[finite_high],-constraints[finite_low]]),
            b_ub=np.r_[high[finite_high],-low[finite_low]],
            A_eq=balance,b_eq=d.qfrc_bias,bounds=[(None,None)]*n,method='highs')
        if not fallback.success and fallback.status!=2:
            fallback=linprog(objective,
                A_ub=np.vstack([constraints[finite_high],-constraints[finite_low]]),
                b_ub=np.r_[high[finite_high],-low[finite_low]],
                A_eq=balance,b_eq=d.qfrc_bias,bounds=[(None,None)]*n,
                method='highs-ipm',options={'presolve':False})
        if fallback.success:
            valid=True;solution=fallback.x
            output.update(feasible=True,status='feasible (LP fallback; QP optimum not certified)')
        elif fallback.status==2:
            output['status']='infeasible (independent LP confirmation)'
        else:
            output['status']='not certified (QP and LP numerical failure)'
    if valid:
        output.update(torque=solution[3*nc:3*nc+6].tolist(),forces=solution[:3*nc].reshape(-1,3).tolist(),residual=float(np.max(np.abs(balance@solution-d.qfrc_bias))))
    return output
