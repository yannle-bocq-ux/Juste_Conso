import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

VARIABLES = ["weight", "horsepower", "cylinders"]
TARGET = "conso_l100km"

def train_ai(path="cars.csv"):
    cars = pd.read_csv(path)
    X = cars[VARIABLES]
    y = cars[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    modele = LinearRegression()
    modele.fit(X_train, y_train)

    test = cars.loc[X_test.index]
    return modele, test

def read_propositions(text):
    text = text.strip().replace(",", ".")
    try:
        value = float(text)
    except ValueError:
        return None
    if not value > 0:
        return None
    return value

def compare(proposition_player, proposition_ai, real_value):
    gap_player = abs(proposition_player - real_value)
    gap_ai = abs(proposition_ai - real_value)
    if gap_player < gap_ai:
        return "player"
    elif gap_ai < gap_player:
        return "ai"
    else:
        return "draw"


def play_game(modele, test, nb_rounds=5):
    cars = test.sample(nb_rounds)
    score_player = 0
    score_ai = 0
    errors_player = []
    errors_ai = []
    names = {"player": "vous", "ai": "ia", "draw": "égalité"}

    numero = 1
    for _, car in cars.iterrows():
        print(f"\nManche {numero} : {car['name']} ({car['year']}) - "
              f"{car['weight']} kg, {car['horsepower']} ch, {car['cylinders']} cm3")

        proposition = None
        while proposition is None:
            proposition = read_propositions(input("Votre estimation (L/100 km) : "))

        prediction_ai = modele.predict(pd.DataFrame([car[VARIABLES]]))[0]
        real_value = car[TARGET]

        winner = compare(proposition, prediction_ai, real_value)
        if winner == "player":
            score_player += 1
        elif winner == "ai":
            score_ai += 1

        errors_player.append(abs(proposition - real_value))
        errors_ai.append(abs(prediction_ai - real_value))

        print(f"  Vraie conso : {real_value:.1f} | Vous : {proposition:.1f} | "
              f"IA : {prediction_ai:.1f} -> gagnant : {names[winner]}")
        print(f"  Score : vous {score_player} - {score_ai} IA")
        numero += 1

    print("\nPartie terminée !")
    print(f"Votre erreur moyenne : {sum(errors_player) / len(errors_player):.2f} L/100 km")
    print(f"Erreur moyenne de l'IA : {sum(errors_ai) / len(errors_ai):.2f} L/100 km")


if __name__ == "__main__":
    modele, test = train_ai()
    play_game(modele, test)
