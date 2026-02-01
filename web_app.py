"""Streamlit Web Interface for Charity Booth Robot"""
import streamlit as st
from charity_recommender import CHARITY_RECOMMENDER, Category, CATEGORY_INFO
from data_manager import DATABASE

st.set_page_config(page_title="Charity Booth", page_icon="🎁", layout="wide")

st.title("🎁 Interactive Charity Booth")

# Sidebar
with st.sidebar:
    st.header("📊 Statistics")
    stats = DATABASE.get_statistics()
    st.metric("Total Visitors", stats.get("total_visitors", 0))
    st.metric("Returning", stats.get("returning_visitors", 0))

# Main tabs
tab1, tab2 = st.tabs(["🔍 Find Projects", "📋 All Projects"])

with tab1:
    st.header("Find Charity Projects")
    interest = st.text_input("What interests you?", placeholder="e.g., education, health")
    
    if st.button("Find", type="primary"):
        projects = CHARITY_RECOMMENDER.recommend_by_interest(interest) if interest else CHARITY_RECOMMENDER.get_top_recommendations()
        
        for p in projects:
            with st.container():
                st.subheader(p.name_en)
                st.caption(p.name_ar)
                st.write(p.description_en)
                st.progress(p.progress_percent / 100)
                st.markdown("---")

with tab2:
    for cat in Category:
        projects = CHARITY_RECOMMENDER.get_by_category(cat.value)
        if projects:
            with st.expander(f"{CATEGORY_INFO[cat.value]['icon']} {cat.value.title()} ({len(projects)})"):
                for p in projects:
                    st.markdown(f"**{p.name_en}** - {p.name_ar}")
