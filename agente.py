"""Decisión tabular en MiniGrid. El simulador gestiona mapa, acciones y recompensa."""
from pathlib import Path
import random
import gymnasium as gym
from importlib import import_module

import_module('minigrid')  # Registra los entornos MiniGrid en Gymnasium.
import yaml
import numpy as np

BASE=Path(__file__).resolve().parent
C=yaml.safe_load((BASE/'config.yaml').read_text(encoding='utf8'))
DAT,MOD=BASE/'datos',BASE/'modelos'


def entorno():
    return gym.make(C['entorno'],max_steps=C['limite'])


def localizar(u):
    llave=next(y for y in range(1,4) if getattr(u.grid.get(1,y),'type',None)=='key')
    puerta=next(y for y in range(1,4) if u.grid.get(2,y).type=='door')
    return llave,puerta


def estado(u,llave,puerta):
    if u.carrying is None:
        fase,fila=0,llave
    else:
        fase=2 if u.grid.get(2,puerta).is_open else 1
        fila=puerta
    x,y=u.agent_pos
    return fase,fila,int(x),int(y),int(u.agent_dir)


def legales(u):
    objeto=u.grid.get(*u.front_pos)
    if objeto is None or objeto.can_overlap():
        return (0,1,2)
    if objeto.type=='key' and u.carrying is None:
        return (0,1,3)
    if objeto.type=='door' and u.carrying is not None:
        return (0,1,5)
    return (0,1)


def mejor(fila,acciones):
    return max(acciones,key=fila.__getitem__)


class Agente:
    def __init__(self,m,seed,alpha,gamma):
        self.m,self.alpha,self.gamma=m,alpha,gamma
        self.rng=random.Random(seed)
        self.moneda=random.Random(seed+10000)
        self.q,self.b={},{}

    def elegir(self,s,acciones,eps):
        self.explorando=False
        if self.m=='Azar':
            return self.rng.choice(acciones)
        if self.m=='Frente':
            return acciones[-1] if len(acciones)>2 else self.rng.choice(acciones)
        if eps and self.rng.random()<eps:
            self.explorando=True
            return self.rng.choice(acciones)
        f=self.q.get(s,[0.]*6)
        if self.m=='Double':
            f=[x+y for x,y in zip(f,self.b.get(s,[0.]*6))]
        return mejor(f,acciones)

    def actualizar(self,s,a,r,nuevo,acciones,fin,trazar=False):
        x,y=self.q,self.q
        if self.m=='Double':
            x,y=(self.q,self.b) if self.moneda.random()<0.5 else (self.b,self.q)
        fila=x.setdefault(s,[0.]*6)
        objetivo=r
        if not fin:
            elegida=mejor(x.get(nuevo,[0.]*6),acciones)
            objetivo+=self.gamma*y.get(nuevo,[0.]*6)[elegida]
        anterior=fila[a]
        fila[a]+=self.alpha*(objetivo-fila[a])
        if trazar:
            return dict(tabla='Q' if self.m=='Q' else 'Q_A' if x is self.q else 'Q_B',
                        anterior=float(anterior),posterior=float(fila[a]),
                        objetivo=float(objetivo),alpha=self.alpha,gamma=self.gamma)

    def guardar(self,ruta):
        claves=sorted(set(self.q)|set(self.b))
        np.savez_compressed(ruta,estados=claves,q=[self.q.get(s,[0.]*6) for s in claves],
                            b=[self.b.get(s,[0.]*6) for s in claves])

    def cargar(self,ruta):
        with np.load(ruta) as z:
            claves=[tuple(s) for s in z['estados'].tolist()]
            self.q=dict(zip(claves,z['q'].tolist()))
            self.b=dict(zip(claves,z['b'].tolist()))


def epsilon(i):
    peso=max(0,1-i/(C['episodios']*C['fraccion']))
    return C['epsilon_final']+peso*(C['epsilon_inicial']-C['epsilon_final'])


class Partida:
    def __init__(self,env,ag,seed,aprende=False,eps=0,trazar=False):
        self.env,self.ag,self.seed=env,ag,seed
        env.reset(seed=seed)
        self.u=env.unwrapped
        self.llave,self.puerta=localizar(self.u)
        self.aprende,self.eps=aprende,eps
        self.fin=False
        self.a=None
        self.r=0
        self.trazar=trazar
        self.traza=None

    def paso(self):
        s=estado(self.u,self.llave,self.puerta)
        self.a=self.ag.elegir(s,legales(self.u),self.eps)
        _,self.r,meta,limite,_=self.env.step(self.a)
        self.fin=meta or limite
        cambio=None
        if self.aprende:
            nuevo=estado(self.u,self.llave,self.puerta)
            cambio=self.ag.actualizar(s,self.a,self.r,nuevo,legales(self.u),self.fin,self.trazar)
        if self.trazar:
            self.traza=dict(estado=s,accion=self.a,recompensa=float(self.r),
                            explora=self.ag.explorando,terminal=bool(self.fin),
                            cambio=cambio)
        if self.fin:
            return [self.seed,self.u.step_count,float(self.r),int(meta),
                    int(self.u.carrying is not None),int(self.u.grid.get(2,self.puerta).is_open)]

    def jugar(self):
        while not self.fin:
            fila=self.paso()
        return fila
