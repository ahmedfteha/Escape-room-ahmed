import csv
import json
import random
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from agente import C,DAT,MOD,Agente,Partida,epsilon,entorno,localizar

CAMPOS='seed pasos retorno exito llave puerta'


def guardar(ruta,campos,filas):
    with ruta.open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(campos.split())
        w.writerows(filas)


def escenarios():
    env=entorno()
    unicos={}
    for seed in range(C['inicio'],C['limite_busqueda']):
        env.reset(seed=seed)
        u=env.unwrapped
        clave=(*localizar(u),int(u.agent_pos[1]),int(u.agent_dir))
        unicos.setdefault(clave,seed)
        if len(unicos)==48:
            break
    env.close()
    assert len(unicos)==48
    filas=[]
    for clave,seed in sorted(unicos.items()):
        fase=next((k for k in ('val','test') if list(clave[:2])==C[k]),'train')
        filas.append([fase,seed,*clave])
    guardar(DAT/'mapas.csv','fase seed llave puerta inicio direccion',filas)


def mapas(fase):
    with (DAT/'mapas.csv').open() as f:
        return [int(r['seed']) for r in csv.DictReader(f) if r['fase']==fase]


def evaluar(env,ag,seed,fase):
    ag.rng.seed(seed+30000)
    return [Partida(env,ag,s).jugar() for s in mapas(fase)]


def ejecutar(tarea):
    fase,m,seed,a,g=tarea
    nombre=f'{fase}_{m}_{seed}_{a}_{g}'
    env=entorno()
    aprende=m in C['metodos']
    ag=Agente(m,seed,a,g)
    salas=mapas('train')
    sorteo=random.Random(seed+20000)
    train=[]
    coste_control=0
    temprano=[]
    t=perf_counter()
    for i in range(C['episodios']):
        train.append(Partida(env,ag,sorteo.choice(salas),aprende,epsilon(i)).jugar())
        if fase=='val' and i+1==C['control']:
            inicio=perf_counter()
            ag.guardar(MOD/(nombre+'_inicio.npz'))
            copia=Agente(m,seed,a,g)
            copia.cargar(MOD/(nombre+'_inicio.npz'))
            temprano=evaluar(env,copia,seed,fase)
            guardar(DAT/(nombre+'_inicio.csv'),CAMPOS,temprano)
            coste_control=perf_counter()-inicio
    tiempo=perf_counter()-t-coste_control if aprende else 0
    if aprende:
        ag.guardar(MOD/(nombre+'.npz'))
    ev=evaluar(env,ag,seed,fase)
    env.close()
    for tipo,filas in [('train',train),('eval',ev)]:
        guardar(DAT/f'{nombre}_{tipo}.csv',CAMPOS,filas)
    b=C['bloque']
    bloques=np.array(train)[:,2].reshape(-1,b).mean(1)
    umbral=next(((i+1)*b for i,x in enumerate(bloques) if x>=C['umbral']),0)
    return [nombre,fase,m,seed,a,g,np.mean(ev,0)[2],np.mean(ev,0)[3],tiempo,umbral,
            np.mean(temprano,0)[2] if temprano else '']


def main():
    DAT.mkdir(exist_ok=True)
    MOD.mkdir(exist_ok=True)
    escenarios()
    pares=[(a,C['gamma']) for a in C['barrido']['alpha']]
    pares+=[(C['alpha'],g) for g in C['barrido']['gamma'] if g!=C['gamma']]
    tareas=[('val',m,s,a,g) for (a,g),m,s in product(pares,C['metodos'],C['semillas_val'])]
    mejores={}
    with ProcessPoolExecutor(max_workers=5) as pool:
        filas=list(pool.map(ejecutar,tareas))
        for m in C['metodos']:
            def media(par):
                return np.mean([x[6] for x in filas if x[2]==m and tuple(x[4:6])==par])
            mejores[m]=max(pares,key=media)
        print(mejores,flush=True)
        (DAT/'elegidos.json').write_text(json.dumps(mejores,indent=2))
        tareas=[('test',m,s,*mejores.get(m,(0,0))) for m,s in
                product(C['metodos']+C['referencias'],C['semillas_test'])]
        filas.extend(pool.map(ejecutar,tareas))
    guardar(DAT/'resumen.csv','id fase metodo seed alpha gamma retorno exito segundos umbral temprano',filas)


if __name__=='__main__':
    main()
