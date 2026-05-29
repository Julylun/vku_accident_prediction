import streamlit as st
import pandas as pd

if "df" not in st.session_state:
    st.session_state.df = pd.DataFrame({"A": [1, 2, 3], "B": ["a", "b", "c"]})

event = st.dataframe(st.session_state.df, on_select="rerun", selection_mode="single-row")
st.write(event)
