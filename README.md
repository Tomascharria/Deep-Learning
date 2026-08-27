# Deep-Learning

Proyectos de redes neuronales: desde MLPs clásicos hasta arquitecturas físicas avanzadas.

1. **Lagrangian_Neural_Network_JAX_Sistema_Masa_Resorte_2D.ipynb**
   El proyecto más avanzado del portafolio. Una Lagrangian Neural Network (LNN) implementada en JAX/Flax que aprende las constantes de resorte de un sistema físico de 25 masas y 72 resortes en 2D a partir de datos de movimiento. A partir del modelo entrenado se calcula el tensor elástico (C11/C12/C22), el módulo elástico 2D y la razón de Poisson del material simulado.

2. **Redes_Densas_KerasTuner_Fashion_MNIST.ipynb**
   Comparación de tres arquitecturas de redes densas (base, profunda, y con Dropout + BatchNormalization) sobre Fashion-MNIST, seguida de una búsqueda automática de hiperparámetros con Keras Tuner (RandomSearch, 10 trials, EarlyStopping).

3. **MLP_Diagnostico_Cancer_Tuning_Hiperparametros.ipynb**
   Red neuronal MLPClassifier aplicada a un dataset de diagnóstico de cáncer. Incluye experimentación manual de arquitecturas y una optimización de hiperparámetros con RandomizedSearchCV, comparando curvas de pérdida y desempeño.

4. **MLP_BatchNorm_Dropout_Clasificacion_Fashion_MNIST.ipynb**
   Perceptrón multicapa en Keras con aceleración GPU: capas Dense combinadas con BatchNormalization y Dropout en cascada, entrenado sobre Fashion-MNIST.

5. **LSTM_Autorregresivo_Prediccion_Demanda_Bicicletas.ipynb**
   Modelo de series de tiempo con una red LSTM para predecir la demanda de bicicletas compartidas. Usa ventanas deslizantes de 24 horas, división cronológica 80/20 (no aleatoria) y evaluación con MAE y R².

6. **Benchmark_7_Modelos_ML_Clasificacion_Fashion_MNIST_GPU.ipynb**
   Comparación en paralelo de 7 algoritmos de clasificación (Árbol de Decisión, Random Forest, Gradient Boosting, SVC lineal/RBF/polinómico y MLP) sobre Fashion-MNIST, acelerados con GPU 
