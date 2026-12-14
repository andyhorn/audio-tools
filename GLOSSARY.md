# Audio Tools

Model-agnostic WAV post-processing: finish raw clips into ready-to-use assets and split recordings into word clips.

## Language

**Finish**:
Post-processing a raw audio clip (optional format conversion, silence trimming, DC offset removal, fades, optional pitch shift, and loudness matching) into a final WAV.
_Avoid_: master, export, postprocess

**Reference cue**:
An existing WAV whose active RMS sets the target loudness when finishing a clip.
_Avoid_: reference sample, target audio

**Line**:
The text spoken in a recording that is to be split into word clips.
_Avoid_: prompt, utterance

**Marker**:
A throwaway first or last word of a line that is to be split into clips. It absorbs edge artifacts and is discarded afterwards.
_Avoid_: sentinel, delimiter, START/END word
