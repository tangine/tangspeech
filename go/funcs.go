package speech

import tm "github.com/tangine/tangine/go/pkg/tangine"

// Funcs exposes local transcription as a TANGDOWN action.
var Funcs = tm.Registry{"Transcribe": {Fn: Transcribe, Usage: "in: {path: string}\nout: {segments: any, model: string}"}}

// Transcribe transcribes one file. Reuse a Transcriber for a queue of recordings.
func Transcribe(c tm.Context, b tm.Backing) error {
	path, err := tm.Arg[string](c, b, "path")
	if err != nil {
		return err
	}
	w := NewTranscriber()
	defer w.Close()
	segments, model, err := w.Transcribe(path)
	if err != nil {
		return err
	}
	if err = b.Set(c, "segments", segments); err != nil {
		return err
	}
	return b.Set(c, "model", model)
}
