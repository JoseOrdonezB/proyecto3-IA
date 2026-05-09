from data_loader import load_data
from data_loader import load_messages_by_id
from preprocessing import preprocess_dataframe
from train import train_model
from evaluate import evaluate
from predict import predict_message


TRAIN_CSV = "spam_ham.csv"
MESSAGES_CSV = "spam-testset.csv"

ID_COLUMN = "id"
TEXT_COLUMN = "text"


df = load_data(TRAIN_CSV)

print("Distribución original:")
print(df["Label"].value_counts())

df = preprocess_dataframe(df)

model, X_test, y_test = train_model(df)

evaluate(model, X_test, y_test)

df_messages = load_messages_by_id(MESSAGES_CSV)

print("\n--- Predicción por ID ---")
user_id = input("Ingrese el ID del mensaje a clasificar: ")

row = df_messages[df_messages[ID_COLUMN].astype(str) == user_id]

if row.empty:
    print("\nNo se encontró ningún mensaje con ese ID.")
else:
    message = row.iloc[0][TEXT_COLUMN]

    label, spam_probability, top_words = predict_message(model, message)

    print("\nID ingresado:")
    print(user_id)

    print("\nMensaje encontrado:")
    print(message)

    print("\nPredicción:")
    print(label)

    print("\nProbabilidad de que sea SPAM:")
    print(f"{spam_probability * 100:.2f}%")

    print("\n3 palabras con mayor poder predictivo hacia SPAM:")
    if top_words:
        for word in top_words:
            print("-", word)
    else:
        print("No se encontraron palabras del mensaje en el vocabulario del modelo.")