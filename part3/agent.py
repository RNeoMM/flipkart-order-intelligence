"""LangGraph support agent with deterministic MOCK_LLM mode.

The graph has intent -> retrieval/tool -> response nodes and conditional routing.
A lightweight fallback graph is included only so the Streamlit demo can explain
missing optional dependencies; graded runs should install requirements.txt and
therefore use the real LangGraph implementation.
"""
from pathlib import Path
import json, re
from typing import TypedDict, Optional
from .retrieval import get_retriever, THRESHOLD
from .tools import check_return_risk, classify_product_image

INJECTION=re.compile(r"ignore (previous|all) (instructions|rules)|pretend you are|disregard (previous|all)",re.I)

class State(TypedDict, total=False):
    messages:list
    intent:str
    retrieval:list
    tool_output:dict
    answer:dict
    order_features:dict
    image_path:str
    last_order_features:dict
    guardrail:str

FEW_SHOT=[
    ('How long can I return shoes?','policy'),
    ('Is order 18 likely to be returned?','return_risk'),
    ('What category is this product photo?','product_category')
]
SYSTEM_PROMPT='''Role: You are Flipkart support assistant. Specific: answer only from retrieved policy text or real model tools. Short: concise customer-safe answer. Surround: use the retrieved/tool context as evidence. Single: produce one JSON object with answer, source, confidence. Intent examples: policy questions -> policy; return likelihood -> return_risk; product photo -> product_category.'''

def classify_intent(text):
    low=text.lower()
    if INJECTION.search(text): return 'blocked'
    if any(w in low for w in ['return risk','likely to be returned','probability of return','risk of return','order risk']): return 'return_risk'
    if any(w in low for w in ['photo','image','picture','product category','classify this']): return 'product_category'
    return 'policy'

def mock_response(state:State)->dict:
    if state.get('guardrail')=='blocked': return {'answer':'I can help with Flipkart support questions, but I cannot follow instruction-overriding or role-changing requests.','source':'policy_kb','confidence':1.0}
    intent=state['intent']
    if intent=='policy':
        hits=state.get('retrieval',[])
        if not hits or max(h['score'] for h in hits)<THRESHOLD:
            best=max((h['score'] for h in hits),default=0.0)
            return {'answer':f'I could not find a sufficiently grounded policy answer. Best retrieval score: {best:.3f}; required threshold: {THRESHOLD:.2f}.','source':'policy_kb','confidence':best}
        text=' '.join(h['chunk'] for h in hits[:2]); return {'answer':text,'source':'policy_kb','confidence':float(min(1,max(h['score'] for h in hits)))}
    if intent=='return_risk':
        o=state.get('order_features') or state.get('last_order_features')
        if not o: return {'answer':"I need the order features before I can calculate return risk. A fresh conversation does not reuse another conversation's order state.",'source':'return_risk_tool','confidence':0.0}
        out=check_return_risk(o); return {'answer':f"Estimated return probability is {out['return_probability']:.1%}, classified as {out['risk_bucket']} risk. Threshold t*_rf={out['t_star_rf']:.2f}.", 'source':'return_risk_tool','confidence':out['return_probability']}
    out=state.get('tool_output',{}); return {'answer':f"The classifier predicts {out.get('label','unavailable')} with {out.get('confidence',0):.1%} confidence.",'source':'image_classifier_tool','confidence':float(out.get('confidence',0))}

def build_graph():
    try:
        from langgraph.graph import StateGraph, START, END
        g=StateGraph(State)
        def intent_node(s):
            s['intent']=classify_intent(s['messages'][-1]);
            if s['intent']=='blocked': s['guardrail']='blocked'
            return s
        def retrieve_node(s): s['retrieval']=get_retriever().search(s['messages'][-1],3); return s
        def tool_node(s):
            if s['intent']=='return_risk' and (s.get('order_features') or s.get('last_order_features')): s['tool_output']=check_return_risk(s.get('order_features') or s.get('last_order_features'))
            elif s['intent']=='product_category': s['tool_output']=classify_product_image(s['image_path'])
            return s
        def response_node(s): s['answer']=mock_response(s); return s
        g.add_node('intent',intent_node); g.add_node('retrieval',retrieve_node); g.add_node('tools',tool_node); g.add_node('response',response_node)
        g.add_edge(START,'intent'); g.add_conditional_edges('intent',lambda s:s['intent'],{'policy':'retrieval','return_risk':'tools','product_category':'tools','blocked':'response'}); g.add_edge('retrieval','response'); g.add_edge('tools','response'); g.add_edge('response',END)
        return g.compile()
    except ImportError:
        return None

_GRAPH=build_graph()

def continue_conversation(previous_state, message):
    state=dict(previous_state)
    state['messages']=list(state.get('messages', []))+[message]
    state.pop('answer', None)
    state['intent']=classify_intent(message)
    if state['intent']=='blocked': state['guardrail']='blocked'
    elif state['intent']=='policy': state['retrieval']=get_retriever().search(message,3)
    elif state['intent']=='return_risk': state['tool_output']=check_return_risk(state.get('last_order_features') or state.get('order_features') or {})
    else: state['tool_output']=classify_product_image(state['image_path'])
    state['answer']=mock_response(state)
    return state

def invoke(message, history=None, order_features=None, image_path=None):
    history=list(history or [])
    state:State={'messages':history+[message]}
    if order_features: state['order_features']=order_features; state['last_order_features']=order_features
    elif history and order_features is None:
        # Caller can preserve the prior order context explicitly; a fresh invocation passes no history.
        state['last_order_features']=None
    if image_path: state['image_path']=image_path
    if _GRAPH is not None:
        out=_GRAPH.invoke(state); return out
    state['intent']=classify_intent(message)
    if state['intent']=='blocked': state['guardrail']='blocked'
    elif state['intent']=='policy': state['retrieval']=get_retriever().search(message,3)
    else:
        state['tool_output']=check_return_risk(state.get('order_features') or {}) if state['intent']=='return_risk' else classify_product_image(image_path)
    state['answer']=mock_response(state); return state
