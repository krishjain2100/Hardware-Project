# LENET understand

TODO: conv2 ka busy sahi karna hai -- currently 1 cycle gap dikhta hai -- usse actual gap dikhana hai and not just ki waiting start ho gyi infact waiting and working ke alag alag signals wud be better

TODO: not just pred calss but show all logits in waveform

## Relu elemnt
- normal ek lement lega and sign bit ke acc output dega

## Relu packed
- P ka paemeter
- spawns P in parallel Relu elemtns and gives their output
- opitmization ke liye the top layer calls with a gud P value like agar 6 channels ka conv hai then P=8 and 16 just waste 2/10 relu circuits so top layer spawns wiht just P=6 so that wastage nahi ho

- TODO: show number of relu spawnd in waveform or smthg

## pool stream
- fixed for 2x2 pools with stride of 2 -- param nahi hai kuch
- data aata hai--computes and output de dega then and there -- steeaming

- agar data read nahi kia and new data ban gaya toh old data lost -- forget it

- Yes. If the output buffer misses the write edge, it can lose that result. pool_stream has no signal telling it whether the buffer accepted the data. It assumes the buffer writes whenever out_we=1.

- That is a limitation of this interface, not intended normal behavior. To support a buffer that might stall, the interface would need an out_ready signal. The pool would hold A and pause accepting inputs until the buffer acknowledges it. In this LeNet, the buffer is designed to accept every asserted write, so no such handshake is present.

## conv line buffer
- optimzied conv -- saves reudndatn memory reads 
- stream guard to do overalpping wihtout any issues
- TODO: show stram guard and number of commited rows behav in waveform
- supports stride=1 only

## 