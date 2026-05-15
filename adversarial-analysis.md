\# Adversarial Analysis: App-Review Sentiment Classifier



\## Per-hypothesis accuracy



I evaluated the fine-tuned sentiment classifier on a 30-row hand-crafted adversarial set. Each group was designed to test a specific failure mode: negation, lexical triggers, domain shift, length extremes, sarcasm, and mixed/other examples.



| Hypothesis category | Correct | Incorrect | Accuracy |

|---|---:|---:|---:|

| domain\_shift | 4 | 1 | 80.0% |

| length\_extreme | 2 | 3 | 40.0% |

| lexical\_trigger | 0 | 5 | 0.0% |

| negation | 3 | 2 | 60.0% |

| other | 5 | 0 | 100.0% |

| sarcasm | 0 | 5 | 0.0% |

| overall | 14 | 16 | 46.7% |



The overall accuracy was 46.7%, which is much lower than what I would want from a production sentiment classifier. The model handled some direct or balanced examples well, but it struggled badly when the examples contained sarcasm or strong sentiment cue words used in reversed contexts.



\## Confirmed hypotheses



The clearest confirmed failure mode was `lexical\_trigger`. The model got 0 out of 5 examples correct in this category. This supports the hypothesis that it over-relies on strong sentiment words instead of understanding the full sentence meaning. For example, rows that include words like “beautiful,” “great,” “amazing,” “reliable,” or “fast” were designed to look positive on the surface while the complete sentence was negative. The model’s failure on this category suggests that those cue words have a strong influence on the decision.



The second confirmed failure mode was `sarcasm`, where the model also got 0 out of 5 correct. This was expected because sarcastic text often says something positive on the surface while meaning the opposite. Examples such as “Perfect, the app crashed right before my meeting” and “Love waiting five minutes for a page to load” require pragmatic understanding. The classifier appears to respond more to the surface positive words than to the sarcastic complaint.



The `length\_extreme` category also showed weakness, with only 2 out of 5 correct. This suggests that very short or long mixed examples can confuse the classifier. Short examples may not provide enough context, while longer examples may contain both positive and negative signals that compete with each other.



\## Refuted hypotheses



The `domain\_shift` category performed better than I expected, with 4 out of 5 correct. I expected the model to struggle more on non-app-review text such as news, sports, recipes, or finance-style sentences. However, the model handled most of these examples reasonably. This suggests that the classifier can sometimes recognize neutral factual language, even when the domain is different from app reviews.



The `other` category was also stronger than expected, with 5 out of 5 correct. These examples included more direct app-review style sentences, such as mixed but understandable user feedback, direct complaints, and straightforward positive claims. This result makes sense because these examples are closer to the model’s training domain. It suggests the model can still perform well when the text resembles normal app-review feedback.



The `negation` category was partially refuted. I expected negation to be a major weakness, but the model got 3 out of 5 correct. This does not mean the model fully understands negation, but it does show that some simple negation patterns were handled better than expected. The remaining incorrect cases still matter because negation can change the entire sentiment of a sentence.



\## What the results reveal about the decision boundary



The results suggest that the model’s decision boundary is strongly influenced by surface-level sentiment cues. When the text contains obvious positive or negative words in a normal app-review context, the model can perform well. However, when those cue words are used sarcastically or are followed by context that reverses the meaning, the model often fails. This means the classifier is not reliably modeling the full sentence meaning; it is often reacting to learned lexical patterns.



A specific decision-boundary insight is that the model appears to treat words like “great,” “amazing,” “love,” “perfect,” and “beautiful” as strong positive evidence, even when the rest of the sentence makes the actual human label negative. This explains why sarcasm and lexical-trigger examples were the weakest categories. For production use, this model would need extra evaluation on sarcastic and contrastive examples before being trusted for real user feedback.

