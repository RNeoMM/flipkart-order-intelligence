from retrieval import evaluate_retrieval
rows=evaluate_retrieval()
for r in rows:
    print(f"{r['query']}\n  retrieved={r['retrieved_docs']}\n  P@3={sum(d in set(r['relevant']) for d in r['retrieved_docs'])}/3={r['precision_at_3']:.3f}; R@3={sum(d in set(r['relevant']) for d in r['retrieved_docs'])}/{len(r['relevant'])}={r['recall_at_3']:.3f}")
print('Average P@3:',sum(r['precision_at_3'] for r in rows)/len(rows))
print('Average R@3:',sum(r['recall_at_3'] for r in rows)/len(rows))
