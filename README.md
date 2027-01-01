# Definidor de inventario para negocios (Prototipo)
**Integrantes:** Juan Justicia, Sebastián Bonilla, Santiago Sisalema  

## Descripción
Aplicación web desarrollada con Python y Streamlit para pequeños negocios como una tienda de abarrotes. Permite cargar CSV/XLSX para pronosticar la demanda diaria con IA y generar recomendaciones claras de reposición, prioridades y estimaciones de ingresos en dólares.

## Cómo ejecutar el proyecto desde cero

1. ## Clonar el repositorio (versión de Python 3.11):
  ##### git clone https://github.com/JST135/Definidor-de-inventario-para-negocios.-prototipo-.git
##### cd Definidor-de-inventario-para-negocios.-prototipo-

2. ## Crear y activar un entorno virtual:
 ##### python -m venv .venv
 ##### .venv\Scripts\activate

3. ## Instalar requerimientos:
##### python -m pip install --upgrade pip
##### pip install -r requirements.txt

4. ## Correr el programa:
##### streamlit run ML_project_main.py

5. ## (extra) probar el navegador:
##### -Abrir http://localhost:8501
##### -Subir hasta 5 archivos desde la carpeta CSV de ejemplo
##### -Configurar parámetros
##### -Presionar "Calcular".

## ¿Cómo mabiar a Python 3.11? (En caso de que haya un error con el TensorFlow)
1. ## Recrear el entorno virtual en la nueva version
##### deactivate
##### Remove-Item -Recurse -Force .venv
##### py -3.11 -m venv .venv
##### .venv\Scripts\activate
##### python --version

2. ## Reinstalar requerimientos
##### python -m pip install --upgrade pip
##### pip install -r requirements.txt

3. ## Correr el programa
##### streamlit run ML_project_main.py



## Créditos y uso académico

Este proyecto es una **adaptación desarrollada únicamente con fines académicos** (sin fines comerciales) para la asignatura *Introducción a la Ingeniería en Inteligencia Artificial* de la Universidad de las Américas (UDLA).

El prototipo está basado en el repositorio original [INVENTORY-OPTIMIZATION-AND-DEMAND-FORECASTING-USING-MACHINE-LEARNING](https://github.com/navadeep-05/INVENTORY-OPTIMIZATION-AND-DEMAND-FORECASTING-USING-MACHINE-LEARNING), creado por **navadeep-05**. Todos los créditos del proyecto base corresponden a su autor original.

## License
This project is licensed under the MIT License.
