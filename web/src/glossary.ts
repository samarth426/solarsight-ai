export const GLOSSARY = {
  flare: ["Solar flare", "A sudden burst of energy and radiation from the Sun. Its light and X-rays reach Earth in about eight minutes."],
  region: ["Active region", "A patch of the Sun with a strong, tangled magnetic field. It often shows dark sunspots, and most big flares start in one."],
  magnetogram: ["Magnetogram", "A map of the Sun's magnetic field. White areas point toward us and black areas point away."],
  flux: ["X-ray brightness", "How strongly the Sun shines in X-rays, measured near Earth in watts per square metre. Scientists call it X-ray flux and use it to rank flares."],
  classes: ["Flare class", "The letters A, B, C, M and X rank flares by strength. Each letter is ten times stronger than the one before."],
  classification: ["Classification", "Sorting something into groups. Here: will this region produce a major flare, yes or no?"],
  probability: ["Probability", "How likely something is, from 0% (never) to 100% (certain)."],
  mae: ["Mean absolute error", "The average size of the mistakes. Take how far off each forecast was, ignore the direction, and average them."],
  falsepos: ["False positive", "A false alarm: the AI raised a flag, but no major flare followed."],
  uncertainty: ["Model uncertainty", "How unsure the AI is. We show it as a range of likely outcomes instead of one number."],
  baseline: ["Simple guess", "A forecast that ignores the images and always gives the same answer. An AI is only useful if it beats this. Scientists call it a baseline."],
  cnn: ["Neural network", "A program that learns visual patterns from thousands of examples. Ours is a small convolutional neural network, or CNN."],
  trees: ["Decision trees", "Hundreds of small yes-or-no flowcharts that each correct the last one's mistakes. Also called gradient boosting."],
  testset: ["Test set", "Examples hidden from the AI during training, so we can check it on sunspot regions it has never seen."],
} as const;
export type TermKey = keyof typeof GLOSSARY;
