import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

VARIABLES = ["weight", "horsepower", "cylinders"]
TARGET = "conso_l100km"

def train_ai(path="cars.csv"):
    X = cars[VARIABLES]
    y = cars[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    modele = LinearRegression()
    modele.fit(X_train, y_train)
    test = cars.loc[X_test.index]

    return modele, test

def read_propositions(text):
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        return None
    if value > 0: 
        return value 

def compare(proposition_player, proposition_ai, real_value):
    ecart_player = abs(proposition_player - real_value)
    ecart_ai = abs(proposition_ai - real_value)
    if ecart_player < ecart_ai:
        return "player"
    elif ecart_ai < ecart_player:
        return "ai"
    else:
        return "draw"

def play_game(modele, test, nb_rounds=5):
    cars = test.sample(nb_rounds)          # 1 : tirer les voitures
    score_player = 0
    score_ai = 0
    errors_player = []
    errors_ai = []
    numero = 1

    for _, car in cars.iterrows():
    print(f"Manche {numero} : {car['name']} ({int(car['year'])}) - "
            f"{int(car['weight'])} kg, {int(car['horsepower'])} ch, "
            f"{int(car['cylinders'])} cm3")

        proposition_player = None
        while proposition_player is None:
            text = input("Votre estimation (L/100 km) : ")
            proposition_player = read_propositions(text)

        proposition_ai = modele.predict(pd.DataFrame([car[VARIABLES]]))[0]
        real_value = car[TARGET]

        winner = compare(proposition_player, proposition_ai, real_value)
        if winner == "player":
            score_player += 1
        elif winner == "ai":
            score_ai += 1

        errors_player.append(abs(proposition_player - real_value))
        errors_ai.append(abs(proposition_ai - real_value))

        print(f"Vraie conso : {real_value} | Vous : {proposition_player} "
              f"| IA : {round(proposition_ai, 1)} -> gagnant : {winner}")
        print(f"Score : vous {score_player} - {score_ai} IA")
        numero += 1

    print("Partie terminée !")
    print(f"Votre erreur moyenne : {sum(errors_player) / len(errors_player):.2f} L/100 km")
    print(f"Erreur moyenne de l'IA : {sum(errors_ai) / len(errors_ai):.2f} L/100 km")


if __name__ == "__main__":
    modele, test = train_ai()
    play_game(modele, test)
    