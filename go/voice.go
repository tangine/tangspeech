package speech

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sync"
	"time"
)

//go:embed voice.py
var worker string

// Segment is a Korean utterance with millisecond offsets from the start of the recording.
type Segment struct {
	StartMS int64  `json:"start_ms"`
	EndMS   int64  `json:"end_ms"`
	Speaker string `json:"speaker"`
	Text    string `json:"text"`
}

// Transcriber serializes requests to a local Python worker shared across files.
type Transcriber struct {
	mu     sync.Mutex
	cmd    *exec.Cmd
	input  io.WriteCloser
	output *json.Decoder
}

// NewTranscriber defers loading the model until the first recording.
func NewTranscriber() *Transcriber { return &Transcriber{} }

func (t *Transcriber) start() error {
	if os.Getenv("TANGOSPEECH_MODEL") == "" {
		return errors.New("set TANGOSPEECH_MODEL to the local model root containing whisper-large-v3")
	}
	python := os.Getenv("TANGOSPEECH_PYTHON")
	if python == "" {
		python = "python3"
		if runtime.GOOS == "windows" {
			python = "python"
		}
	}
	cmd := exec.Command(python, "-P", "-X", "utf8", "-u", "-c", worker)
	cmd.Stderr = os.Stderr
	input, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		input.Close()
		return err
	}
	if err = cmd.Start(); err != nil {
		return fmt.Errorf("start TANGOSPEECH_PYTHON: %w", err)
	}
	t.cmd, t.input, t.output = cmd, input, json.NewDecoder(out)
	return nil
}

type response struct {
	Segments []Segment `json:"segments"`
	Model    string    `json:"model"`
	Error    string    `json:"error"`
}

// Transcribe returns the utterances and model identifier for one local recording.
func (t *Transcriber) Transcribe(path string) ([]Segment, string, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, "", err
	}
	info, err := os.Stat(abs)
	if err != nil {
		return nil, "", err
	}
	if !info.Mode().IsRegular() {
		return nil, "", errors.New("a local audio file is required")
	}
	if t.cmd == nil {
		if err = t.start(); err != nil {
			return nil, "", err
		}
	}
	var r response
	done := make(chan error, 1)
	input, output := t.input, t.output
	go func() {
		if e := json.NewEncoder(input).Encode(abs); e != nil {
			done <- e
			return
		}
		done <- output.Decode(&r)
	}()
	timer := time.NewTimer(2 * time.Hour)
	defer timer.Stop()
	select {
	case err = <-done:
		if err != nil {
			t.stop()
			return nil, "", fmt.Errorf("local STT worker stopped unexpectedly (check Python, model and memory): %w", err)
		}
	case <-timer.C:
		t.stop()
		<-done
		return nil, "", errors.New("local STT worker timed out after 2 hours")
	}
	if r.Error != "" {
		return nil, "", fmt.Errorf("local STT: %s", r.Error)
	}
	if r.Model == "" || r.Segments == nil {
		return nil, "", errors.New("invalid STT response")
	}
	return r.Segments, r.Model, nil
}

func (t *Transcriber) stop() {
	if t.cmd == nil {
		return
	}
	_ = t.cmd.Process.Kill()
	_ = t.input.Close()
	_ = t.cmd.Wait()
	t.cmd, t.input, t.output = nil, nil, nil
}

// Close releases the local worker and its model memory.
func (t *Transcriber) Close() { t.mu.Lock(); defer t.mu.Unlock(); t.stop() }
