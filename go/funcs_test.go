package speech

import (
	tm "github.com/toulminhq/toulmin/go/pkg/toulmin"
	"testing"
)

func TestRequiredPath(t *testing.T) {
	if Transcribe(tm.NewContext(), nil) == nil {
		t.Fatal("missing path accepted")
	}
}
