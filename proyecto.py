"""Entradas del proyecto, entrenamiento interactivo y demostración."""
import argparse
import json
import random
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler,HTTPServer
from agente import BASE,C,DAT,MOD,Agente,Partida,epsilon,entorno
from experimentos import guardar, mapas, evaluar, CAMPOS


class Sesion:
    def __init__(self,m):
        self.m=m
        self.seed=C['semillas_test'][0]
        a,g=json.loads((DAT/'elegidos.json').read_text())[m]
        self.ag=Agente(m,self.seed,a,g)
        self.rng=random.Random(self.seed+20000)
        self.env=entorno()
        self.salas=mapas('train')
        self.registro=[]
        self.fin=None
        self.p=None
        self.replay=None
        self.env_demo=entorno()

    def mostrar_prueba(self,i):
        modelo=Agente(self.m,self.seed,0,0)
        modelo.cargar(next(MOD.glob(f'test_{self.m}_{self.seed}_*.npz')))
        self.replay=Partida(self.env_demo,modelo,mapas('test')[i],trazar=True)

    def avanzar(self,n):
        if self.replay:
            if n and not self.replay.fin:
                self.replay.paso()
            p=self.replay
        else:
            for _ in range(n):
                if self.fin:
                    break
                if self.p is None or self.p.fin:
                    self.p=Partida(self.env,self.ag,self.rng.choice(self.salas),True,epsilon(len(self.registro)),trazar=True)
                fila=self.p.paso()
                if fila:
                    self.registro.append(fila)
                    if len(self.registro)==C['episodios']:
                        self.guardar()
                        break
            p=self.p
        u=p.u
        return dict(x=int(u.agent_pos[0]),y=int(u.agent_pos[1]),d=int(u.agent_dir),
                    key=p.llave,door=p.puerta,has=u.carrying is not None,
                    opened=u.grid.get(2,p.puerta).is_open,action=p.a,t=u.step_count,
                    eps=p.eps,seed=p.seed,done=p.fin,reward=p.r,final=self.fin,
                    limit=C['limite'],total=C['episodios'],demo=self.replay is not None,
                    traza=p.traza,returns=[round(f[2],5) for f in self.registro])

    def guardar(self):
        # Evaluar en otro entorno para conservar el último estado del entrenamiento en pantalla.
        with entorno() as env_prueba:
            pruebas=evaluar(env_prueba,self.ag,self.seed,'test')
        ruta=BASE/'sesiones'/(self.m+datetime.now().strftime('_%Y%m%d_%H%M%S_%f'))
        ruta.mkdir(parents=True)
        self.ag.guardar(ruta/'modelo.npz')
        guardar(ruta/'entrenamiento.csv',CAMPOS,self.registro)
        guardar(ruta/'prueba.csv',CAMPOS,pruebas)
        self.fin=dict(exitos=sum(f[3] for f in pruebas),pasos=sum(f[1] for f in pruebas)/len(pruebas),
                      carpeta='sesiones/'+ruta.name)
        print('Sesión guardada en',ruta,flush=True)

    def cerrar(self):
        self.env.close()
        self.env_demo.close()


class Servidor(BaseHTTPRequestHandler):
    def enviar(self,tipo,data):
        self.send_response(200)
        self.send_header('Content-Type',tipo+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path!='/':
            return self.send_error(404)
        self.enviar('text/html',(BASE/'visor.html').read_bytes())

    def do_POST(self):
        if self.headers.get('X-Sala')!='1':
            return self.send_error(403)
        modo=self.path[1:]
        s=self.server.sesion
        if modo in C['metodos']:
            if s:
                s.cerrar()
            s=self.server.sesion=Sesion(modo)
            n=1
        elif s is None:
            return self.send_error(400)
        elif modo in ['demo'+str(i) for i in range(8)]:
            s.mostrar_prueba(int(modo[-1]))
            n=0
        elif modo=='volver':
            s.replay=None
            n=0
        elif modo in ['1','5','50','500','2000']:
            n=int(modo)
        else:
            return self.send_error(400)
        self.enviar('application/json',json.dumps(s.avanzar(n)).encode())

    def log_message(self,*args):
        pass


def directo():
    with HTTPServer(('127.0.0.1',0),Servidor) as server:
        server.sesion=None
        url=f'http://127.0.0.1:{server.server_port}/'
        print('Escape Room',url,'· Ctrl+C para terminar',flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if server.sesion:
                server.sesion.cerrar()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--experimentos',action='store_true')
    parser.add_argument('--comprobar',action='store_true')
    args=parser.parse_args()
    if args.experimentos:
        import experimentos
        experimentos.main()
    if args.experimentos or args.comprobar:
        import analizar
        analizar.main()
    else:
        directo()
