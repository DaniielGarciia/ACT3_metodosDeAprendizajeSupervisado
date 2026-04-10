import heapq
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# BASE DE CONOCIMIENTO - RED DE ESTACIONES METRO MEDELLÍN
# Cada estación contiene sus conexiones con el tiempo en minutos
# Línea A (Desde el Norte - Hacia el Sur): Niquía → La Estrella
# Línea B (Desde el Centro - Hacia el Occidente): San Antonio → San Javier

BASE_CONOCIMIENTO = {
    # --- LÍNEA A (Desde el Norte - Hacia el Sur) ---
    "Niquía":        {"Bello": 3},
    "Bello":         {"Niquía": 3,       "Madera": 3},
    "Madera":        {"Bello": 3,        "Acevedo": 4},
    "Acevedo":       {"Madera": 4,       "Tricentenario": 5},
    "Tricentenario": {"Acevedo": 5,      "Caribe": 4},
    "Caribe":        {"Tricentenario": 4,"Universidad": 4},
    "Universidad":   {"Caribe": 4,       "Hospital": 3},
    "Hospital":      {"Universidad": 3,  "Prado": 3},
    "Prado":         {"Hospital": 3,     "Parque Berrío": 3},
    "Parque Berrío": {"Prado": 3,        "San Antonio": 3},
    "San Antonio":   {"Parque Berrío": 3,"Alpujarra": 3,    "Cisneros": 4},
    "Alpujarra":     {"San Antonio": 3,  "Exposiciones": 3},
    "Exposiciones":  {"Alpujarra": 3,    "Industriales": 3},
    "Industriales":  {"Exposiciones": 3, "Poblado": 4},
    "Poblado":       {"Industriales": 4, "Aguacatala": 4},
    "Aguacatala":    {"Poblado": 4,      "Ayurá": 4},
    "Ayurá":         {"Aguacatala": 4,   "Envigado": 3},
    "Envigado":      {"Ayurá": 3,        "Itagüí": 4},
    "Itagüí":        {"Envigado": 4,     "Sabaneta": 3},
    "Sabaneta":      {"Itagüí": 3,       "La Estrella": 4},
    "La Estrella":   {"Sabaneta": 4},

    # --- LÍNEA B (Centro - Occidente) ---
    "Cisneros":      {"San Antonio": 4,  "Suramericana": 3},
    "Suramericana":  {"Cisneros": 3,     "Estadio": 3},
    "Estadio":       {"Suramericana": 3, "Floresta": 3},
    "Floresta":      {"Estadio": 3,      "Santa Lucía": 3},
    "Santa Lucía":   {"Floresta": 3,     "San Javier": 3},
    "San Javier":    {"Santa Lucía": 3},
}


# MOTOR DE INFERENCIA - ALGORITMO DIJKSTRA
# Encuentra la ruta de menor tiempo entre dos estaciones

def inferir_mejor_ruta(grafo, origen, destino):
    
    """
    Se aplica Dijkstra para encontrar la ruta óptima entre la base de conocimiento.
    Retorna: (tiempo_total, lista_de_estaciones)

    """
    if origen not in grafo or destino not in grafo:
        return None, []

    cola = [(0, origen, [origen])]
    visitados = set()

    while cola:
        costo, actual, camino = heapq.heappop(cola)

        if actual in visitados:
            continue
        visitados.add(actual)

        if actual == destino:
            return costo, camino

        for vecino, peso in grafo[actual].items():
            if vecino not in visitados:
                heapq.heappush(cola, (costo + peso, vecino, camino + [vecino]))

    return None, []

# GENERACIÓN DEL DATASET DE ENTRENAMIENTO

def generar_dataset(grafo, n=300):
    
    """
    Se genera un dataset sintético de viajes en este ejemplo del Metro de Medellín.
    Incluyendo algunas variables del contexto: hora, clima, tráfico.
    
    """
    estaciones = list(grafo.keys())
    data = []

    for _ in range(n):
        origen  = random.choice(estaciones)
        destino = random.choice(estaciones)

        if origen == destino:
            continue

        costo, _ = inferir_mejor_ruta(grafo, origen, destino)
        if costo is None:
            continue

        # Variables que se tendran del contexto en el viaje
        
        hora    = random.randint(5, 23)
        clima   = random.choice(["soleado", "lluvia", "nublado"])
        trafico = random.choice(["bajo", "medio", "alto"])
        
        
        # Condicion para calcular tiempo real según condiciones del viaje (simulación)
        
        tiempo = costo
        if trafico == "alto":
            tiempo += random.randint(4, 8)
        elif trafico == "medio":
            tiempo += random.randint(1, 4)
        if clima == "lluvia":
            tiempo += random.randint(1, 3)

        data.append([origen, destino, costo, hora, clima, trafico, tiempo])

    df = pd.DataFrame(data, columns=[
        "origen", "destino", "distancia_base",
        "hora", "clima", "trafico", "tiempo_total"
    ])
    return df

# ENTRENAMIENTO DEL ÁRBOL DE DECISIÓN
# Se hara la clasificación de cada viaje como: rápido, medio o lento

def entrenar_modelo(df):
    """
    Entrena un árbol de decisión con criterio Gini.
    Variable objetivo: categoría del tiempo del viaje.
    """

    # Clasificar tiempo del viaje (variable objetivo)
    def clasificar(t):
        if t <= 12:
            return "rapido"
        elif t <= 20:
            return "medio"
        else:
            return "lento"

    df["categoria"] = df["tiempo_total"].apply(clasificar)

    # Codificar variables categóricas
    le = LabelEncoder()
    df_modelo = df.copy()
    for col in ["origen", "destino", "clima", "trafico"]:
        df_modelo[col] = le.fit_transform(df_modelo[col])

    X = df_modelo[["origen", "destino", "distancia_base", "hora", "clima", "trafico"]]
    y = df_modelo["categoria"]

    # División entrenamiento / prueba (80% / 20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Entrenar árbol de decisión
    modelo = DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        random_state=42
    )
    modelo.fit(X_train, y_train)

    # Evaluar modelo
    pred = modelo.predict(X_test)
    acc  = accuracy_score(y_test, pred)

    print("\n" + "="*50)
    print("  EVALUACIÓN DEL ÁRBOL DE DECISIÓN")
    print("="*50)
    print(f"  Exactitud del modelo : {acc:.2%}")
    print("\n  Reporte por categoría:")
    print(classification_report(y_test, pred, zero_division=0))

    return modelo, le

# ============================================================
# INTERFAZ PRINCIPAL
# Permite al usuario ingresar estaciones de origen y destino, y muestra la mejor ruta
# ============================================================

def mostrar_estaciones():
    estaciones = sorted(BASE_CONOCIMIENTO.keys())
    print("\n" + "="*50)
    print("  ESTACIONES DISPONIBLES")
    print("="*50)
    linea_a = ["Niquía","Bello","Madera","Acevedo","Tricentenario",
               "Caribe","Universidad","Hospital","Prado","Parque Berrío",
               "San Antonio","Alpujarra","Exposiciones","Industriales",
               "Poblado","Aguacatala","Ayurá","Envigado","Itagüí",
               "Sabaneta","La Estrella"]
    linea_b = ["Cisneros","Suramericana","Estadio",
               "Floresta","Santa Lucía","San Javier"]
    print("  LÍNEA A (Norte → Sur):")
    print("  " + " → ".join(linea_a))
    print("\n  LÍNEA B (Centro → Occidente):")
    print("  San Antonio → " + " → ".join(linea_b))
    print("="*50)

def main():
    print("\n" + "*"*50)
    print("*  METRO DE MEDELLÍN - SISTEMA INTELIGENTE  *")
    print("*  Aprendizaje Supervisado: Árbol de Decisión *")
    print("*"*50)

    # Generar dataset y entrenar modelo al inicio
    
    print("\n  Generando dataset y entrenando modelo...")
    df     = generar_dataset(BASE_CONOCIMIENTO, 300)
    modelo, le = entrenar_modelo(df)
    print("  Modelo listo.\n")

    while True:
        mostrar_estaciones()
        print("\n  Escribe 'salir' para terminar.")

        origen = input("\n  Estación de ORIGEN  : ").strip()
        if origen.lower() == "salir":
            print("\n  ¡Hasta luego!\n")
            break

        destino = input("  Estación de DESTINO : ").strip()
        if destino.lower() == "salir":
            print("\n  ¡Hasta luego!\n")
            break

        # Se busca la mejor ruta con Dijkstra

        costo, ruta = inferir_mejor_ruta(BASE_CONOCIMIENTO, origen, destino)

        if costo is None:
            print("\n  ERROR: Estación no encontrada o sin ruta disponible.")
            continue

        # Simulacion de las condiciones del viaje

        hora    = random.randint(5, 23)
        clima   = random.choice(["soleado", "lluvia", "nublado"])
        trafico = random.choice(["bajo", "medio", "alto"])

        # Predeciciones de categorías con el árbol de decisión planteado

        entrada = pd.DataFrame([[origen, destino, costo, hora, clima, trafico]],
                               columns=["origen","destino","distancia_base",
                                        "hora","clima","trafico"])
        for col in ["origen", "destino", "clima", "trafico"]:
            entrada[col] = le.fit_transform(entrada[col])

        prediccion = modelo.predict(entrada)[0]

        # Resultados para el usuario

        print("\n" + "="*50)
        print("  RESULTADO DEL VIAJE")
        print("="*50)
        print(f"  Ruta     : {' → '.join(ruta)}")
        print(f"  Paradas  : {len(ruta)-1}")
        print(f"  Tiempo base       : {costo} minutos")
        print(f"  Hora de viaje     : {hora}:00")
        print(f"  Clima             : {clima}")
        print(f"  Tráfico           : {trafico}")
        print(f"  Predicción IA     : Viaje {prediccion.upper()}")
        print("="*50)

if __name__ == "__main__":
    main()