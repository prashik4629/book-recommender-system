from flask import Flask, jsonify
import pickle
import numpy as np

app = Flask(__name__)

popular_df = pickle.load(open('model/popular.pkl','rb'))
pt = pickle.load(open('model/books.pkl','rb'))
similarity_scores = pickle.load(open('model/similarity.pkl','rb'))


def recommend(book_name):
    index = np.where(pt.index == book_name)[0][0]
    similar_items = sorted(list(enumerate(similarity_scores[index])), key=lambda x: x[1], reverse=True)[1:6]

    data = []
    for i in similar_items:
        item = pt.index[i[0]]
        data.append(item)

    return data


@app.route('/')
def home():
    return "Book Recommender API Running"


@app.route('/popular')
def popular():
    return jsonify(popular_df.to_dict(orient='records'))


@app.route('/recommend/<book_name>')
def get_recommendation(book_name):
    try:
        recs = recommend(book_name)
        return jsonify(recs)
    except:
        return jsonify({"error":"Book not found"})


if __name__ == '__main__':
    app.run(debug=True)
