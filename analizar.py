import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agente import BASE,C,DAT,MOD,Agente,entorno
from experimentos import guardar,evaluar

FIG=BASE/'figuras'
nombres={'Q':'Q-learning','Double':'Double Q','Azar':'Azar','Frente':'Frente'}
colores=dict(zip(nombres,['#6d40ce',"#DADADA",'#a34c21','#41556e']))


def leer(f,tipo):
    return np.loadtxt(DAT/(f['id']+'_'+tipo+'.csv'),skiprows=1,delimiter=',')


def comprobar(filas):
    with (DAT/'mapas.csv').open() as f:
        mapas=list(csv.DictReader(f))
    conjuntos=[{(r['llave'],r['puerta']) for r in mapas if r['fase']==k} for k in ('train','val','test')]
    assert len(set.union(*conjuntos))==sum(map(len,conjuntos))==6
    assert len(mapas)==48 and len(filas)==74
    for m in ['Q','Double']:
        ag=Agente(m,41,1,1)
        ag.q[1]=[3,2,0,0,90,0]
        ag.b[1]=[1,8,0,0,90,0]
        ag.q[0]=[0.]*6
        ag.b[0]=[0.]*6
        ag.actualizar(0,0,0,1,(0,1),False)
        if m=='Q':
            assert ag.q[0][0]==3
        else:
            assert (ag.q[0][0],ag.b[0][0]) in [(1,0),(0,2)]
    env=entorno()
    n=0
    for f in filas:
        tipos=['train','eval']+(['inicio'] if f['fase']=='val' else [])
        for tipo in tipos:
            d=leer(f,tipo)
            assert len(d)==(C['episodios'] if tipo=='train' else 8)
            np.testing.assert_allclose(d[:,2],d[:,3]*(1-0.9*d[:,1]/C['limite']))
            assert np.all(d[:,3]<=d[:,5]) and np.all(d[:,5]<=d[:,4])
            if tipo!='train':
                ag=Agente(f['metodo'],int(f['seed']),0,0)
                if ag.m in C['metodos']:
                    sufijo='_inicio.npz' if tipo=='inicio' else '.npz'
                    ag.cargar(MOD/(f['id']+sufijo))
                np.testing.assert_allclose(evaluar(env,ag,int(f['seed']),f['fase']),d)
                n+=len(d)
    env.close()
    print('OK · Episodios de evaluación reproducidos:',n)


def main():
    FIG.mkdir(exist_ok=True)
    with (DAT/'resumen.csv').open() as f:
        filas=list(csv.DictReader(f))
    comprobar(filas)
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':10})
    metricas=[]
    fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
    b=C['bloque']
    for m in nombres:
        grupo=[f for f in filas if f['fase']=='test' and f['metodo']==m]
        datos=np.vstack([leer(f,'eval') for f in grupo])
        train=np.stack([leer(f,'train')[:,2].reshape(-1,b).mean(1) for f in grupo])
        y,sd=train.mean(0),train.std(0,ddof=1)
        x=np.arange(1,len(y)+1)*b
        ax.plot(x,y,label=nombres[m]+' (5)',color=colores[m],marker='.' if m=='Double' else None)
        ax.fill_between(x,y-sd,y+sd,color=colores[m],alpha=.1)
        u=[int(f['umbral']) for f in grupo if int(f['umbral']) and m in C['metodos']]
        r=[m,datos[:,2].mean(),datos[:,2].std(ddof=1),*datos[:,3:].mean(0),
           datos[:,1].mean(),np.mean([float(f['segundos']) for f in grupo]),
           len(u),np.median(u) if u else '',y[0],y[-1]]
        metricas.append(r)
    guardar(DAT/'metricas.csv','metodo retorno de exito llave puerta pasos segundos alcanzan mediana primero ultimo',metricas)
    ax.set(xlabel='Episodios de entrenamiento',ylabel='Retorno medio por bloque de 30')
    ax.grid(alpha=.2)
    ax.legend(loc='lower right',ncol=2,fontsize=9)
    fig.savefig(FIG/'curvas.png',dpi=165)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),sharey=True,layout='constrained')
    resumen=[]
    for ax,k,otro in zip(axes,['alpha','gamma'],['gamma','alpha']):
        valores=C['barrido'][k]
        for m in C['metodos']:
            for col in ['temprano','retorno']:
                y=[np.mean([float(f[col]) for f in filas if f['fase']=='val'
                            and f['metodo']==m and float(f[k])==v and float(f[otro])==C[otro]])
                   for v in valores]
                ep=C['control'] if col=='temprano' else C['episodios']
                resumen.extend([[m,k,v,ep,z] for v,z in zip(valores,y)])
                ax.plot(range(5),y,linestyle='--' if col=='temprano' else '-',color=colores[m],
                        marker='o' if m=='Q' else 'x',label=f'{nombres[m]} · {ep} (3)')
        ax.set_xticks(range(5),valores)
        ax.set_xlabel(f'{k}   ({otro} = {C[otro]})')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Retorno de validación')
    axes[1].legend(fontsize=8,loc='lower right')
    fig.savefig(FIG/'barrido.png',dpi=165)
    guardar(DAT/'barrido.csv','metodo parametro valor episodios retorno',resumen)
    fig,axes=plt.subplots(2,3,figsize=(8,4.4),layout='constrained')
    for i,m in enumerate(C['metodos']):
        f=next(f for f in filas if f['fase']=='test' and f['metodo']==m)
        with np.load(MOD/(f['id']+'.npz')) as z:
            tablas=z['q'] if m=='Q' else (z['q']+z['b'])/2
            pares=list(zip(z['estados'],tablas))
        for fase,ax in enumerate(axes[i]):
            matriz=np.full((3,3),np.nan)
            for (p,fila,x,y,d),q in pares:
                if p==fase and fila==C['test'][int(fase>0)]:
                    matriz[y-1,x-1]=np.fmax(matriz[y-1,x-1],max(q))
            ax.set_facecolor('#e7e7ef')
            ax.imshow(matriz,cmap='BuGn',vmin=0,vmax=1)
            for (y,x),v in np.ndenumerate(matriz):
                label='' if np.isnan(v) else f'{v:.2f}'
                if x==1 and y!=C['test'][1]-1: label='■'
                if x==2 and y==2: label='Meta'
                if x==1 and y==C['test'][1]-1 and fase<2: label='Puerta'
                if x==0 and y==C['test'][0]-1 and fase==0: label='Llave'
                ax.text(x,y,label,ha='center',va='center',fontsize=9,color='white' if v>.62 else '#1c203c')
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(['Buscar llave','Abrir puerta','Salir'][fase],fontsize=10)
            if fase==0:ax.set_ylabel(nombres[m],fontsize=10)
    fig.savefig(FIG/'valores.png',dpi=165)
    plt.close('all')


if __name__=='__main__':
    main()
