import numpy as np
import math
import matplotlib.pyplot as plt
import numpy.random
from scipy.special import exp1


class NdParamMec:
    "Non dimensional Mechanical parameters"

class ParamComp:
    "Computational parameters"

class ParamHydro:
    "Hydraulic and poroelastic parameters (dimensionless + physical scales)"

#-------------------------------------------#
# Computational parameter definition
#-------------------------------------------#
pc=ParamComp()
pc.dx=0.2                           # grid size
pc.n=128                             # number of points
pc.tol=1.0E-7                        # error tolerance
pc.nitrkmax=30                       # maximum number of iteration in a rkf step
pc.nitmax=10000                        # maximum number of iterations 
pc.hmin=1.0E-12                      # minimum time step
pc.hmax=1.0E10                       # maximum time step (CFL for diffusion equation)
pc.safe=0.8                         # safety factor for RKF iterations

#-------------------------------------#
# ND Mechanical parameter definition
#-------------------------------------#
pnd=NdParamMec()
pnd.alpha=0.2
pnd.eta=1.0E-8
pnd.a=np.ones(pc.n)
pnd.b=np.ones(pc.n)
pnd.taupinf=0.0*np.ones(pc.n)
pnd.h=10*pc.n*pc.dx
pnd.sigma_eff_nd=np.ones(pc.n)  # initialized to sigma0/sigma* = 10 below

#-------------------------------------------#
# Hydraulic / poroelastic parameters
#-------------------------------------------#
ph=ParamHydro()
# Reference scales discussed previously
ph.Lstar=1.0e-2                 # m
ph.Tstar=1.0e7                  # s
ph.sigstar=1.0e6                # Pa
ph.Vstar=ph.Lstar/ph.Tstar      # m/s
ph.Dstar=ph.Lstar**2/ph.Tstar   # m2/s
ph.Qstar=ph.Lstar**3/ph.Tstar   # m3/s (3D volumetric rate; used in 2D plane-strain line-source model per thickness)

# Physical hydraulic parameters (representative values; adjust to the reservoir)
ph.D=0.5                        # hydraulic diffusivity, m2/s
ph.eta_f=1.0e-3                 # fluid viscosity, Pa.s
ph.rho_f=1000.0                 # fluid density, kg/m3
ph.g=9.81                       # m/s2
ph.Ss=1.0e-6                    # specific storage, 1/m
ph.k=ph.eta_f*ph.D*ph.Ss        # permeability, m2, consistent with D=k/(eta_f*Ss)
ph.b_res=100.0                  # reservoir thickness, m
ph.G=30.0e9                     # shear modulus, Pa
ph.lam=30.0e9                   # drained Lamé parameter, Pa
ph.lam_u=40.8e9                 # undrained Lamé parameter, Pa (for reference / 3D solution)
ph.biot=0.6                     # Biot coefficient (not rate-state a/b)
ph.sigma0=10.0e6                # initial compressive effective normal stress, Pa

# Dimensionless hydraulic parameters for this code
ph.D_nd=ph.D/ph.Dstar
ph.Q_nd=1.0e4/(30.0*24.0*3600.0)/ph.Qstar  # 10^4 m3/month converted to m3/s then nondimensionalized
ph.G_nd=ph.G/ph.sigstar
ph.lam_nd=ph.lam/ph.sigstar
ph.lam_u_nd=ph.lam_u/ph.sigstar
ph.alpha_biot=ph.biot
pnd.sigma_eff_nd[:]=ph.sigma0/ph.sigstar

# 2D square domain and point source. Coordinates are dimensionless (x/Lstar,y/Lstar).
ph.xmin=-0.5*pc.n*pc.dx
ph.xmax= 0.5*pc.n*pc.dx
ph.ymin=ph.xmin
ph.ymax=ph.xmax
ph.xs=3.0                       # source x coordinate, dimensionless
ph.ys=4.0                       # source y coordinate, dimensionless (non-zero)
ph.injection_type='linear'        # 'step', 'linear', or 'periodic'
ph.Qbase_nd=ph.Q_nd             # maximum / plateau injection rate, dimensionless
ph.ramp_time_nd=1.0             # linear ramp duration, dimensionless time
ph.period_nd=10.0               # periodic injection period, dimensionless time
ph.duty_cycle=0.5               # fraction of each period with injection on
ph.nquad=120                    # time quadrature points for injection-history convolution

#-------------------------------------------#
# Initial conditions (ND variables)
#-------------------------------------------#
v0=1.0       # initial normalized slip rate
th0=1/v0      # initial normalized state variable
t=0.0       # initial time
h=0.001     # initial time step


x=np.arange(-0.5*pc.n*pc.dx,0.5*pc.n*pc.dx,pc.dx)
iasp=np.where(np.abs(x)<5)
ianti=np.where(np.abs(x)>=5)


phi=np.log(v0)*np.ones(pc.n)
nu=np.log(th0)*np.ones(pc.n)

phi[iasp]=np.log(0.001)
#pnd.a[ianti]=7


#-------------------------------------------#
# Injection histories and 2D poroelastic response
#-------------------------------------------#
def injection_step(t_nd,ph):
    """Injection en échelon : débit constant dès t=0."""
    return ph.Qbase_nd if t_nd >= 0.0 else 0.0

def injection_linear(t_nd,ph):
    """Injection en rampe linéaire jusqu'à Qbase_nd."""
    return ph.Qbase_nd*min(max(t_nd/ph.ramp_time_nd,0.0),1.0)

def injection_periodic(t_nd,ph):
    """Injection périodique en créneaux, contrôlée par period_nd/duty_cycle."""
    phase=(t_nd % ph.period_nd)/ph.period_nd
    return ph.Qbase_nd if phase < ph.duty_cycle else 0.0

def injection_rate_nd(t_nd,ph):
    """Sélection du scénario d'injection demandé dans ph.injection_type."""
    scenarios={'step': injection_step,
               'linear': injection_linear,
               'periodic': injection_periodic}
    if ph.injection_type not in scenarios:
        raise ValueError("injection_type must be 'step', 'linear', or 'periodic'")
    return scenarios[ph.injection_type](t_nd,ph)

def poroelastic_on_fault(t_nd,x_fault,ph):
    """Pressure and plane-strain stress changes at points (x_fault, y=0).

    Uses Goebel et al. (2017), Eqs. (3), (6), and (9): 2D axisymmetric
    line-source pressure/stress response. The point source in the plan is
    therefore uniform in the out-of-plane direction over reservoir thickness.
    """
    x_m=np.asarray(x_fault,dtype=float)*ph.Lstar
    y_m=np.zeros_like(x_m)
    xs_m=ph.xs*ph.Lstar
    ys_m=ph.ys*ph.Lstar
    dx=x_m-xs_m
    dy=y_m-ys_m
    r2=dx*dx+dy*dy
    r2=np.maximum(r2,1.0e-18)

    if t_nd <= 0.0:
        z=np.zeros_like(x_m)
        return z,z,z

    # Discretize the injection history and apply the convolution theorem (Eq. 6).
    tau_nd=np.linspace(0.0,t_nd,ph.nquad+1)
    q_nd=np.array([injection_rate_nd(tt,ph) for tt in tau_nd])
    dq_nd=np.diff(q_nd)
    # Initial step Q(0) plus subsequent changes in injection rate.
    increments=np.concatenate(([q_nd[0]],dq_nd))
    ages_nd=t_nd-tau_nd
    ages_nd[0]=t_nd
    valid=ages_nd>1.0e-14
    ages_s=ages_nd[valid]*ph.Tstar
    dQ=increments[valid]*ph.Qstar

    # Hydraulic transmissivity T = k b rho g / eta; u = r^2/(4 D age).
    transmissivity=ph.k*ph.b_res*ph.rho_f*ph.g/ph.eta_f
    pressure=np.zeros_like(x_m)
    stress_xx=np.zeros_like(x_m)
    stress_xy=np.zeros_like(x_m)
    stress_yy=np.zeros_like(x_m)
    for age_s,dq in zip(ages_s,dQ):
        u=r2/(4.0*ph.D*age_s)
        u=np.maximum(u,1.0e-14)
        W=exp1(u)
        # Eq. (3): pressure response to a step in injection rate.
        pressure += dq*ph.rho_f*ph.g/(4.0*np.pi*transmissivity)*W
        # Eq. (9): plane-strain poroelastic stress response.
        pref=-dq*ph.alpha_biot*ph.eta_f*ph.G/(4.0*np.pi*ph.b_res*ph.k*(ph.lam+2.0*ph.G))
        radial=(1.0-np.exp(-u))/u
        stress_xx += pref*(1.0-2.0*(dx*dx/r2)*radial-W)
        stress_yy += pref*(1.0-2.0*(dy*dy/r2)*radial-W)
        stress_xy += pref*(-2.0*(dx*dy/r2)*radial)

    return pressure,stress_xy,stress_yy

def update_hydraulic_stress(t_nd,x_fault,ph,pnd):
    """Update frictional loading and effective normal stress on the 1D fault."""
    dp,dtau_xy,dsigma_yy=poroelastic_on_fault(t_nd,x_fault,ph)
    # Compression-positive convention for sigma_eff: sigma0 + solid stress - alpha*p.
    sigma_eff=ph.sigma0+dsigma_yy-ph.biot*dp
    pnd.sigma_eff_nd=np.maximum(sigma_eff/ph.sigstar,1.0e-6)
    # taupinf is normalized by b*sigma* in the original rate-state formulation.
    pnd.taupinf=dtau_xy/(ph.sigstar*np .maximum(pnd.b,1.0e-12))
    return dp,dtau_xy,dsigma_yy

def gthilb(phi,pc):
    
    F=np.fft.fft(np.exp(phi))
    
  #  print(np.shape(F))
    
    k=np.fft.fftfreq(pc.n,pc.dx)
    
  #  print(np.shape(k))
    inz=np.where(np.abs(k)>0)
    iz=np.where(k==0)
   
    F[iz]=np.zeros(np.shape(iz))

    F[inz]=np.abs(k[inz]*2*math.pi)*((1+np.exp(-4*pnd.h*np.abs(k[inz]*2*math.pi)))/(1-np.exp(-4*pnd.h*np.abs(k[inz]*2*math.pi))))*F[inz]
    
    #print(np.shape(F))

    gthc=np.fft.ifft(F)
    
    gth=gthc.real
    
   # print(np.shape(gth))
    
    #gth=np.reshape(gth,(pc.n,1))
    
    return gth

def frns(phi,nu,pnd,pc):
    
    gth=gthilb(phi, pc)
    
    #print(np.shape(gth))
    #print(np.shape(pnd.taupinf))
    #print(np.shape(pnd.b))
    #print(np.shape(phi))
    #print(np.shape(nu))

    # sigma_eff_nd is updated from pore pressure + poroelastic normal stress
    # before each global time step. taupinf contains the poroelastic shear stress.
    sigma_ratio=np.maximum(pnd.sigma_eff_nd,1.0e-6)
    F=-0.5*gth -(np.exp(phi)-1)/pnd.h + pnd.taupinf +sigma_ratio*pnd.b*(np.exp(phi)-np.exp(-nu))

    # The normal-stress factor also enters the rate-state direct-effect term.
    F=F/(pnd.alpha*pnd.a*sigma_ratio+pnd.eta*np.exp(phi))
    
    #print(np.shape(F))  
    return F

def grns(phi,nu):

    F=np.exp(-nu)-np.exp(phi)

    return F

def rkf(phi,nu,h,pnd,pc):
    

    c21=1/4
    c31=3/32
    c32=9/32
    c41=1932/2197
    c42=-7200/2197
    c43=7296/2197
    c51=439/216
    c52=-8
    c53=3680/513
    c54=-845/4104
    c61=-8/27
    c62=2
    c63=-3544/2565
    c64=1859/4104
    c65=-11/40

    r1  =  1/360
    r3  = -128/4275
    r4  = -2197/75240
    r5  =  1/50
    r6  =  2/55

    c1  =  25/216
    c3  =  1408/2565
    c4  =  2197/4104
    c5  = -1/5
    c6 = 2/55

    passtep=0
    iterrk=0
    
    

    while passtep==0 and iterrk <= pc.nitrkmax:
        iterrk+=1


        # Compute values needed to compute truncation error estimate and
        # the 4th order RK estimate.
            
        
        k1 = h * frns(phi,nu,pnd,pc)
        l1 = h * grns(phi,nu)
        
        #print(np.shape(k1))
        #print(np.shape(l1))
    


        dphi = c21*k1
        dnu = c21*l1
        
        k2 = h * frns(phi+dphi,nu+dnu,pnd,pc)
        l2 = h * grns(phi+dphi,nu+dnu)


        dphi = c31*k1+c32*k2
        dnu = c31*l1+c32*l2
        
        k3 = h * frns(phi+dphi,nu+dnu,pnd,pc)
        l3 = h * grns(phi+dphi,nu+dnu)


        dphi = c41*k1+c42*k2+c43*k3
        dnu = c41*l1+c42*l2+c43*l3
        
        k4 = h * frns(phi+dphi,nu+dnu,pnd,pc)
        l4 = h * grns(phi+dphi,nu+dnu)



        dphi = c51*k1+c52*k2+c53*k3+c54*k4
        dnu = c51*l1+c52*l2+c53*l3+c54*l4

        k5 = h * frns(phi+dphi,nu+dnu,pnd,pc)
        l5 = h * grns(phi+dphi,nu+dnu)


        dphi = c61*k1+c62*k2+c63*k3+c64*k4+c65*k5
        dnu = c61*l1+c62*l2+c63*l3+c64*l4+c65*l5
        
        k6 = h * frns(phi+dphi,nu+dnu,pnd,pc)
        l6 = h * grns(phi+dphi,nu+dnu)


        
        # Error estimation
        err=r1*np.array([k1, l1])+r3*np.array([k3, l3])+r4*np.array([k4, l4])+r5*np.array([k5, l5])+r6*np.array([k6, l6])
        errmax=np.max(abs(err))

        if errmax <= pc.tol and errmax>=0:
            passtep=1
            
            phi=phi+c1 * k1 + c3 * k3 + c4 * k4 + c5 * k5 +c6 * k6
            nu=nu+c1 * l1 + c3 * l3 + c4 * l4 + c5 * l5 + c6*l6
            
            
            if errmax>0:
                h=np.min(np.array([pc.safe*h*((pc.tol/errmax)**0.25), pc.hmax]))


        if errmax>pc.tol:
            h=np.max(np.array([pc.safe*h*((pc.tol/errmax)**0.25), pc.hmin]))

   

    return phi,nu,h

#-------------------------------------------#
# Iterations
#-------------------------------------------#
T=np.array([t])
Phi=np.array([phi])
Nu=np.array([nu])
phimax=np.array([np.max(phi)])

phiref=np.max(phi)

for iter in range(0,pc.nitmax,1):
    
    #--counter
    if iter%100 == 0:
        print("iteration ",iter," max iteration: ",pc.nitmax," time (nd): ",t," slip rate (nd): ",np.exp(np.max(phi)))
    
    #--update hydraulic pressure and poroelastic stresses along the fault
    dp_fault,dtau_fault,dsigma_fault=update_hydraulic_stress(t,x,ph,pnd)

    #--update phi, nu and h
    phi,nu,h = rkf(phi,nu,h,pnd,pc)
    
    #--update time
    t+=h

    #--plot & store results
    if np.abs(np.max(phi)-phiref)>1:
        #--plot profiles
        phiref=np.max(phi)
        #plt.plot(x,phi)
        
        #--store
        T=np.append(T,[t])
        Phi=np.append(Phi,phi)
        Nu=np.append(Nu,nu)
        phimax=np.append(phimax,[np.max(phi)])
        
        Phi=np.reshape(Phi,(int(len(Phi)/(pc.n)),pc.n))
        Nu=np.reshape(Nu,(int(len(Nu)/(pc.n)),pc.n))

#%%
#-------------------------------------------#
# Plot
#-------------------------------------------#
#plt.contour(x,np.log10(np.max(T)-T[0:1000]),np.log10(np.exp(Phi[0:1000])),30)
#plt.contour(x,T,np.log10(np.exp(Phi)),30)
#plt.contour(x,np.log10(T[1:pc.nitmax+1]),np.log10(np.exp(Phi[1:pc.nitmax+1])),30)
#plt.colorbar(orientation='vertical')
#plt.show()

#plt.plot(np.log10(np.max(T)-T[0:1000]),np.log10(np.exp(phimax[0:1000])),'-+k')
#plt.xlim([-5,-4.8])
#plt.plot(np.log10(T[1:pc.nitmax+1]),np.log10(np.exp(phimax[1:pc.nitmax+1])),'-+k')
plt.plot(T,np.log10(np.exp(phimax)),'-+k')
plt.show()

#plt.plot(T,np.log10(np.exp(Nu)),'-+k')
#plt.show()

#plt.plot(T,pnd.a*Phi+Nu,'-+k')
#plt.show()

#-------------------------------------------#
# Hydraulic / poroelastic diagnostics
#-------------------------------------------#
# Re-evaluate the fields at the final simulation time.
dp_fault,dtau_fault,dsigma_fault=update_hydraulic_stress(t,x,ph,pnd)

# 2D square geometry, horizontal 1D fault and off-fault injection point.
y_grid=np.linspace(ph.ymin,ph.ymax,100)
x_grid=np.linspace(ph.xmin,ph.xmax,100)
X2,Y2=np.meshgrid(x_grid,y_grid)
plt.figure()
plt.plot([ph.xmin,ph.xmax],[0,0],'k-',label='Faille y=0')
plt.plot(ph.xs,ph.ys,'r*',markersize=12,label='Source')
plt.xlim(ph.xmin,ph.xmax); plt.ylim(ph.ymin,ph.ymax)
plt.xlabel('x (L*)'); plt.ylabel('y (L*)'); plt.axis('equal'); plt.legend(); plt.title('Géométrie 2D')

plt.figure()
plt.plot(x,dp_fault/1.0e6,'b-',label='Surpression Δp (MPa)')
plt.plot(x,dsigma_fault/1.0e6,'r--',label='Δσyy (MPa)')
plt.plot(x,dtau_fault/1.0e6,'k:',label='Δτxy (MPa)')
plt.xlabel('x le long de la faille (L*)'); plt.ylabel('Contrainte (MPa)'); plt.legend(); plt.title('Réponse poroélastique sur la faille')
plt.show()
