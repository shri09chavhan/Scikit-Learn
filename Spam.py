from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from joblib import dump
texts = [
    "Win money now",
    "Claim your free prize",
    "Congratulations you won",
    "Free offer just for you",
    "Get rich quick",
    "Limited time reward",
    "Exclusive bonus for you",
    "You have been selected",
    "Earn cash from home",
    "Special promotion available",
    "Instant reward waiting",
    "Unlock your premium benefit",
    "Congratulations you are chosen",
    "Act now to receive benefits",
    "You qualify for a special program",
    "Get access to exclusive content",
    "Early users receive extra rewards",
    "Don’t miss this opportunity",
    "Hurry up limited slots",
    "Join now and gain more",
    "Call me when you are free",
    "Let's meet tomorrow",
    "How are you doing today",
    "Hey are you coming today",
    "Did you complete the assignment",
    "Please send me the notes",
    "Let's go for lunch",
    "I will call you later",
    "What time is the meeting",
    "See you in the evening",
    "Can you help me with this",
    "Don't forget about the class",
    "Are we still on for today",
    "Let me know when you arrive",
    "I am running a bit late",
    "Thanks for your help",
    "Good morning have a nice day",
    "See you tomorrow",
    "Let's study together",
    "Please review my code"
]

labels = [
    1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,
    0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0
]


vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)


model = MultinomialNB()
model.fit(X, labels)


dump(model, "spam_model.joblib")
dump(vectorizer, "vectorizer.joblib")

print("Spam model trained and saved.")