import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
from part3.agent import invoke

st.set_page_config(page_title='Flipkart Order Intelligence', page_icon='🛍️', layout='wide')
st.title('Flipkart Order Intelligence & Support Assistant')
st.caption('Offline-first demo • deterministic MOCK_LLM • real Part 1 artifact • Part 2 artifact becomes available after Fashion-MNIST training')
if 'history' not in st.session_state: st.session_state.history=[]

with st.sidebar:
    st.subheader('Order risk')
    category=st.selectbox('Product category',['Apparel','Electronics','Home','Footwear','Beauty'])
    price=st.number_input('Price (INR)',100,50000,1999)
    discount=st.number_input('Discount %',0.0,75.0,20.0)
    payment=st.selectbox('Payment',['COD','Prepaid_Card','Prepaid_UPI','Wallet'])
    tenure=st.number_input('Customer tenure (days)',1,2500,180)
    prev_orders=st.number_input('Previous orders',0,100,4)
    prev_returns=st.number_input('Previous returns',0,100,1)
    distance=st.number_input('Delivery distance (km)',2.0,2200.0,120.0)
    days=st.number_input('Delivery days',1,21,4)
    weekend=st.checkbox('Weekend order')
    rating=st.number_input('Rating (0 = missing)',0.0,5.0,4.0)
    order_features={'product_category':category,'price_inr':price,'discount_pct':discount,'payment_method':payment,'customer_tenure_days':tenure,'num_previous_orders':prev_orders,'num_previous_returns':prev_returns,'delivery_distance_km':distance,'delivery_days':days,'is_weekend_order':int(weekend),'rating_given':None if rating==0 else rating}

for m in st.session_state.history:
    with st.chat_message(m['role']): st.write(m['content'])

prompt=st.chat_input('Ask about a policy, order risk, or product category...')
if prompt:
    st.session_state.history.append({'role':'user','content':prompt})
    out=invoke(prompt, history=[x['content'] for x in st.session_state.history[:-1]], order_features=order_features)
    answer=out['answer']
    text=answer['answer']
    st.session_state.history.append({'role':'assistant','content':text})
    with st.chat_message('assistant'): st.write(text); st.caption(f"source={answer['source']} • confidence={answer['confidence']:.3f}")
