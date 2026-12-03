# Tomorrow’s epilepsy conference

[Watch the 84-second demo](../../../README.md#conference-demo) · [Download the MP4](brainlens.mp4?raw=true) · [English captions](conference.en.vtt) · [Conference packet with editable slides](conference-packet.zip?raw=true)

[![Watch a physician and their agent prepare a conference from three recordings of one public case](brainlens.gif)](../../../README.md#conference-demo)

| Time | What happens |
| --- | --- |
| 0:00 | A physician asks what to show at tomorrow’s epilepsy conference and what the team still needs to settle. |
| 0:07 | The agent receives the Reader question on interictal contact LB10 and expands the review to one seizure and both interictal recordings from the same patient. |
| 0:16 | The Reader shows the acquired LC7 and LC8 seizure tracings together. The dataset annotates onset at 120 s. Timing analysis marks LC7 at 124.75 s and LC8 at 140.75 s. |
| 0:42 | In the first five-minute interictal recording, 1,147 of 1,150 detections occur in five multi-shaft groups. The second recording has two local marks, both on LB10. The first recording’s saved LB10 judgment is Uncertain. |
| 1:07 | The physician chooses the agenda. The agent prepares the editable PowerPoint and offline evidence sheet. A link in the sheet opens LC7 at 124.75 s in the original workspace. |

The public case is HUP134 from the HUP iEEG Epilepsy Dataset. The source files are one ictal and two interictal SEEG recordings from the same presurgical session. The 16 s interval is the difference between two algorithm timing marks. Its clinical interpretation is the question the team takes to conference. [OpenNeuro ds004100 v1.1.3, CC0](https://openneuro.org/datasets/ds004100/versions/1.1.3) · [Interictal file provenance](../../../inputs/HUP134/PROVENANCE.json)

Recorded with [BrainLens 43e1dfc](https://github.com/zyp5511/BrainLens/commit/43e1dfc70fc9bc86c46093251267ec623dcb79de). The English dialogue is scripted and voiced with synthetic speech. The screen recordings, Reader questions and replies, MCP evidence queries, and conference export were captured from the running software. The Uncertain judgment was saved in an earlier demonstration review.

Unzip the case packet to open index.html and slides.pptx offline. The original-waveform links require the workbench and source recordings from the exporting workspace. The public research ID is retained in the dataset credits.

[Try BrainLens](../../../README.md#quick-start) · [Earlier launch walkthrough](../README.md)
