# import streamlit as st

# st.title("Streamlit Application")

# st.header("Hello")

# st.subheader("Welcome")

# # st.text("Welocme to my page")

# # st.write("Web Page")

# # st.markdown("Web Page 2")

# # st.caption("Web Page 3")

# name=st.text_input("enter your name")
# st.write("your name is ", name)

# age=st.number_input("Enter age",18,65,20)

# gender=st.radio("Gender",["Male","Female"])
# dob=st.date_input("Selct DOB")
# hobby=st.multiselect("Hobbies",["Reading","Sports","Music"])
# submit=st.button("Submit")



# import pandas as pd
# df=pd.DataFrame({
#     "Name":["A","B","C"],
#     "Age":[20,21,25]
# })
# st.dataframe(df)
# st.bar_chart(df,x="Name",y="Age")

# line_chart_data = pd.DataFrame({
#     "Month": ["Jan", "Feb", "Mar", "Apr", "May"],
#     "Sales": [150, 200, 250, 300, 350],
#     "Expenses": [100, 150, 200, 250, 300]
# })
# st.line_chart(line_chart_data, x="Month", y=["Sales", "Expenses"])
# st.line_chart(line_chart_data, x="Month", y="Expenses")

# scatter_data = pd.DataFrame({
#     "X Value": [10, 20, 30, 40, 50],
#     "Y Value": [15, 25, 35, 45, 55],
#     "Category": ["A", "B", "A", "B", "A"]
# })
# st.scatter_chart(scatter_data, x="X Value", y="Y Value", color="Category")

# import streamlit as st
# st.success('This is a success message!', icon="✅")
# st.info('This is a purely informational message', icon="ℹ️")



# import streamlit as st

# st.link_button("Go to gallery", "https://www.fcbarcelona.com/en/football/first-team/photos")

# import streamlit as st

# sentiment_mapping = ["one", "two", "three", "four", "five"]
# selected = st.feedback("stars")
# if selected is not None:
#     st.markdown(f"You selected {sentiment_mapping[selected]} star(s).")


# import streamlit as st
# st.balloons()


import streamlit as st
import numpy as np
import pickle

with open("dt_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Iris Species Prediction App")

sepal_length = st.number_input("Sepal Length", 0.0, 10.0, 5.0)
sepal_width = st.number_input("Sepal Width", 0.0, 10.0, 5.0)
petal_length = st.number_input("Petal Length", 0.0, 10.0, 5.0)
petal_width = st.number_input("Petal Width", 0.0, 10.0, 5.0)

predict = st.button("Predict Feature")

if predict:
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    prediction = model.predict(input_data)

    species = ["Setosa", "Versicolor", "Virginica"]

    st.success(f"Predicted species is {species[prediction[0]]}")
