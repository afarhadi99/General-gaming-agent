# Third-party notices

Most score hooks in `games/build_list.py` are adapted from klaus-gamer (https://github.com/Pavogani/klaus-gamer), used under this licence:

```
MIT License

Copyright (c) 2026 The Klaus Project LLC

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The games themselves are not part of this repository. `games/fetch.py` downloads each one from its author's own repository, under that author's licence.

## The vision model

`harness/model_player.py` and `submit/model_server.py` are our own code, but they follow ideas and settings that others worked out and published on
Kaggle. We could not find a licence stated in these notebooks, so nothing was copied from them. Thank you to:

- nihilisticneuralnet, [GGA: QwenFN agent](https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent): a planner and an actor on this model
- lightningv08, [Qwen3.8-Flash-Next 125B + Background Coach](https://www.kaggle.com/code/lightningv08/0-294-qwen3-8-flash-next-125b-background-coach): the coach in the background
- kindasomethin, [Thinking Coach, Fast Actor, Turn Mode](https://www.kaggle.com/code/kindasomethin/gga-0-415-thinking-coach-fast-actor-turn-mode): games in turns belong to the coach, and a coach cut off while thinking is asked once more to finish. From the versions built on it, also the coach's one conversation for the whole game, the pictures from just before a sudden change, the list of inputs that did nothing on a screen, the picture of changes, and turns only for moves with the mouse (harness/model_player.py; switched off until measured)
  The coach's small programs that play five times a second, and what they can see (colours, what moves, the thing that obeys the keys), also follow theirs; the language, its interpreter and all helpers are our own (harness/autopilot.py)
- ozertuu, [GGA Agent 0.429+](https://www.kaggle.com/code/ozertuu/gga-agent-0-429) and [SGLang Cache Builder](https://www.kaggle.com/code/ozertuu/gga-0-414-sglang-cache-builder): the ready-made server
- goodpjw2008, [Many Versions, No Clear Gain](https://www.kaggle.com/code/goodpjw2008/gga-many-versions-no-clear-gain): measurements of what does not help, and the measured idea that a thing is found again better by a box drawn round it than by a colour in numbers (`like` in harness/autopilot.py, written from scratch)
- dfranzen: the server build (`pennyroyal-v253`), the 4-bit model and its helper, and how to start them

The model (Qwen3.8-Flash-Next) and the server are attached on Kaggle under their own terms and are not part of this repository.

## The decision model and Gemma

`submit/decision_server.py` loads and asks Drex Max and Gemma 4 the way the organisers' starter notebooks do (martynaplomecka on Kaggle:
[Drex Max](https://www.kaggle.com/code/martynaplomecka/gga-starter-drex-max-decision-model),
[Gemma 4 31B](https://www.kaggle.com/code/martynaplomecka/gga-starter-gemma-4-31b-on-transformers)). The code is ours. The models are attached on Kaggle and
not part of this repository: Drex Max by Nace.AI under its Open RAIL-M licence, Gemma 4 by Google under Apache 2.0.
