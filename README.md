# Escape Room — Robot que aprende a escapar

Proyecto de aprendizaje por refuerzo. El robot debe encontrar una llave, abrir una puerta y llegar a la meta en MiniGrid-DoorKey-5x5-v0. Se comparan Q-learning, Double Q-learning, una política aleatoria y una regla heurística (Frente).

## Abrir el proyecto

1. Extrae **todo** el contenido del ZIP en una carpeta llamada `EscapeRoom`.
2. Instala Python 3.12 si no lo tienes.
3. En Windows, haz doble clic en `Iniciar_Windows.bat`. El instalador crea un entorno virtual local, instala las dependencias y abre el visor. Se necesita internet para instalar los paquetes la primera vez.
4. Si el navegador no se abre automáticamente, copia la dirección http://127.0.0.1:... que aparece en el terminal.

También puedes abrir la carpeta extraída en VS Code y ejecutar en el terminal de PowerShell (o en cualquier terminal con Python):

```powershell
python --version
Get-ChildItem
python -m pip install -r requirements.txt
python proyecto.py
```

En PowerShell, `Get-ChildItem` debe mostrar, entre otros archivos, `requirements.txt` y `proyecto.py`. Si no aparecen, entra en la carpeta donde extrajiste el ZIP. No hace falta abrir `visor.html` directamente.

## Ver cómo aprende

- El entrenamiento empieza desde una tabla vacía.
- Selecciona Normal para observar cada decisión. Usa Rápido o Turbo cuando quieras avanzar muchas acciones; Máxima permite terminar el entrenamiento en poco tiempo.
- Pausa detiene el entrenamiento. +1 paso ejecuta una acción cada vez.
- Al acabar un episodio, el entorno se reinicia. Se actualizan el contador, los éxitos, la exploración ε y la curva del retorno reciente.
- Cambia el algoritmo o pulsa Reiniciar para comenzar desde cero.
- Ver agente entrenado carga el modelo guardado de la semilla 41 y permite repetir una de las ocho configuraciones de prueba, sin cambiar las tablas de la sesión actual. La primera configuración se resuelve en 13 acciones con Q-learning.
- Las sesiones completas se guardan automáticamente en `sesiones/`, sin sobrescribir los datos del informe.
- Para cerrar el programa usa Ctrl+C en el terminal.

## Reproducir el experimento

```bash
python proyecto.py --comprobar
python proyecto.py --experimentos
```

La primera orden comprueba las actualizaciones y repite las 1.024 partidas de evaluación de los modelos guardados. También vuelve a calcular las métricas y las figuras a partir de los CSV. La segunda reentrena todos los modelos con las semillas y los hiperparámetros de config.yaml, y sobrescribe los resultados originales. Utiliza una copia del proyecto si quieres conservarlos. Los tiempos dependen del ordenador.

## Resultados finales

Cada método se evalúa en 8 inicios de prueba con 5 semillas. La desviación estándar se calcula sobre los 40 retornos de prueba. Los pasos incluyen los episodios fallidos.

| Método | Retorno medio ± DE | Éxito | Pasos medios |
| --- | ---: | ---: | ---: |
| Q-learning | 0,8594 ± 0,0099 | 100 % | 12,5 |
| Double Q-learning | 0,8594 ± 0,0099 | 100 % | 12,5 |
| Azar | 0,0572 ± 0,1424 | 17,5 % | 76,475 |
| Frente | 0,6105 ± 0,2123 | 97,5 % | 34,4 |

## Estructura

| Archivo | Función |
| --- | --- |
| agente.py | Estado, acciones, algoritmos de aprendizaje y episodios |
| config.yaml | Parámetros, semillas, presupuestos y conjuntos |
| experimentos.py | Protocolo experimental, barrido y evaluación |
| analizar.py | Comprobaciones, métricas y figuras |
| proyecto.py | Servidor local para el entrenamiento en directo y ejecución de los experimentos |
| visor.html | Interfaz que comunica con el servidor Python |
| datos/ | CSV originales de entrenamiento, validación y prueba |
| modelos/ | Tablas Q guardadas en NPZ |
| figuras/ | Curvas, barrido, mapas de valores y captura del visor |
| Memoria.pdf | Memoria técnica |
| Memoria.html | Fuente editable de la memoria |

## Antes de entregar

La memoria de siete páginas de contenido, más portada, referencias y anexo, contiene dos campos pendientes de completar personalmente: URL del repositorio GitHub y declaración de la revisión realizada por el autor. Revisa y adapta la explicación después de ejecutar el proyecto y comprender sus decisiones. El informe indica el apoyo de IA y las comprobaciones automatizadas ya realizadas. Actualiza los campos de Memoria.html, ábrelo en el navegador e imprime con destino Guardar como PDF, tamaño A4, sin márgenes ni encabezados, con gráficos de fondo. Verifica el PDF antes de entregar.

El proyecto está comprobado en Linux con Python 3.12 y Chromium. El lanzador .bat está preparado para Windows, pero aún no se ha ejecutado en ese sistema.
