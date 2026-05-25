package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"golang.org/x/term"
)

// ===== ANSI / PALETTE / GLYPHS =====

const Esc = "\x1b"

func RgbFg(r, g, b int) string { return fmt.Sprintf("%s[38;2;%d;%d;%dm", Esc, r, g, b) }
func RgbBg(r, g, b int) string { return fmt.Sprintf("%s[48;2;%d;%d;%dm", Esc, r, g, b) }

const (
	Reset      = "\x1b[0m"
	Bold       = "\x1b[1m"
	Dim        = "\x1b[2m"
	Italic     = "\x1b[3m"
	BeginSync  = "\x1b[?2026h"
	EndSync    = "\x1b[?2026l"
	HideCursor = "\x1b[?25l"
	ShowCursor = "\x1b[?25h"
	ClearLine  = "\x1b[2K\r"
	ClearToEnd = "\x1b[J"
)

func MoveUp(n int) string { return fmt.Sprintf("\x1b[%dA", n) }

var (
	BG        = [3]int{16, 14, 10}
	Panel     = [3]int{24, 21, 15}
	Text      = [3]int{235, 228, 210} // main text
	DimRgb    = [3]int{138, 130, 112} // secondary
	Muted     = [3]int{110, 103, 87}  // thinking content
	Accent    = [3]int{212, 165, 116} // warm amber
	AccentDim = [3]int{138, 109, 74}
	CodeBg    = [3]int{20, 17, 12}
	Error     = [3]int{196, 84, 74}
)

const (
	UserGlyph  = "❯" // user prompt
	AgentGlyph = "⟡" // agent response prefix
	ThinkGlyph = "⌖" // thinking section label
	ToolBar    = "│" // tool call left bar
	ErrorGlyph = "⚠" // error indicator
	CursorBar  = "▎" // cursor / pulse indicator
	BreathDot  = "●" // idle wait
	CodeBar    = "░" // code block left border
)

var BrailleFrames = []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}

var startTime = time.Now()

func secsSinceStart() float64 { return time.Since(startTime).Seconds() }

func fg(c [3]int) string { return RgbFg(c[0], c[1], c[2]) }
func bg(c [3]int) string { return RgbBg(c[0], c[1], c[2]) }

func lerpColor(from, to [3]int, t float64) [3]int {
	if t < 0 {
		t = 0
	}
	if t > 1 {
		t = 1
	}
	var out [3]int
	for i := 0; i < 3; i++ {
		out[i] = from[i] + int(float64(to[i]-from[i])*t)
	}
	return out
}

// pulseAlpha returns a 0..1 sine on time since program start.
func pulseAlpha(freqHz float64) float64 {
	return (math.Sin(2*math.Pi*freqHz*secsSinceStart()) + 1) / 2
}

func breathingFg(from, to [3]int, freq float64) string {
	return fg(lerpColor(from, to, pulseAlpha(freq)))
}

// ===== TYPES =====

type ParserState int

const (
	Normal   ParserState = 0
	Thinking ParserState = 1
)

type Section struct {
	Kind    int // 0=thinking, 1=response
	Content strings.Builder
}

type ToolCall struct {
	ID        string
	Name      string
	Command   string
	Output    string
	Done      bool
	Executing bool
	Started   time.Time
}

type TurnState struct {
	sync.Mutex
	Sections   []Section
	State      ParserState
	TagBuffer  strings.Builder
	ToolCalls  []ToolCall
	LinesDrawn int
	StreamDone bool
	TokensSeen bool
}

func (s *TurnState) appendContent(text string) {
	if text == "" {
		return
	}
	kind := 0 // thinking
	if s.State == Normal {
		kind = 1 // response
	}
	n := len(s.Sections)
	if n == 0 || s.Sections[n-1].Kind != kind {
		s.Sections = append(s.Sections, Section{Kind: kind})
		n++
	}
	s.Sections[n-1].Content.WriteString(text)
}

// Block is a sum type dispatched by renderBlock.
type BlockKind int

const (
	BlockUserLive BlockKind = iota
	BlockUserCommitted
	BlockAgentThinking
	BlockAgentResponse
	BlockCodeBlock
	BlockToolHeader
	BlockToolCommand
	BlockToolExecuting
	BlockToolOutput
	BlockError
)

type Block struct {
	Kind      BlockKind
	Text      string
	Lines     []string
	Lang      string
	Streaming bool
	Cursor    bool
	Spinner   string
	Elapsed   float64
	Shimmer   int
}

// Message is an OpenAI-compatible chat message.
type Message struct {
	Role       string         `json:"role"`
	Content    string         `json:"content"`
	ToolCalls  []RespToolCall `json:"tool_calls,omitempty"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
	Name       string         `json:"name,omitempty"`
}

type RespToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// ===== STREAMING PARSER =====

// ProcessToken feeds a streamed token through the <think>/</think> state machine.
func ProcessToken(s *TurnState, tok string) {
	s.TagBuffer.WriteString(tok)
	for {
		buf := s.TagBuffer.String()
		if s.State == Normal {
			if idx := strings.Index(buf, "<think>"); idx >= 0 {
				s.appendContent(buf[:idx])
				s.State = Thinking
				rest := buf[idx+len("<think>"):]
				s.TagBuffer.Reset()
				s.TagBuffer.WriteString(rest)
				continue
			}
		} else {
			if idx := strings.Index(buf, "</think>"); idx >= 0 {
				s.appendContent(buf[:idx])
				s.State = Normal
				rest := buf[idx+len("</think>"):]
				s.TagBuffer.Reset()
				s.TagBuffer.WriteString(rest)
				continue
			}
		}
		// Flush all but a trailing partial-tag prefix (max 7 chars: len("</think")-1).
		const keep = 7
		if len(buf) > keep {
			flush := buf[:len(buf)-keep]
			s.appendContent(flush)
			rest := buf[len(buf)-keep:]
			s.TagBuffer.Reset()
			s.TagBuffer.WriteString(rest)
		}
		break
	}
}

func (s *TurnState) flushBuffer() {
	if s.TagBuffer.Len() > 0 {
		s.appendContent(s.TagBuffer.String())
		s.TagBuffer.Reset()
	}
}

// ===== TEXT TYPE RENDERERS =====

const wrapCol = 70

func wrapText(s string, width int) []string {
	if s == "" {
		return nil
	}
	var out []string
	for _, para := range strings.Split(s, "\n") {
		words := strings.Fields(para)
		if len(words) == 0 {
			out = append(out, "")
			continue
		}
		line := ""
		for _, w := range words {
			if line == "" {
				line = w
				continue
			}
			if utf8.RuneCountInString(line)+1+utf8.RuneCountInString(w) > width {
				out = append(out, line)
				line = w
			} else {
				line += " " + w
			}
		}
		if line != "" {
			out = append(out, line)
		}
	}
	return out
}

func padTo(s string, width int) string {
	r := []rune(s)
	if len(r) >= width {
		return string(r[:width])
	}
	return s + strings.Repeat(" ", width-len(r))
}

type fenceSeg struct {
	code bool
	lang string
	text string
}

func splitFences(content string) []fenceSeg {
	var segs []fenceSeg
	lines := strings.Split(content, "\n")
	inCode := false
	var cur []string
	lang := ""
	flush := func(code bool, lang string) {
		if len(cur) == 0 {
			return
		}
		segs = append(segs, fenceSeg{code: code, lang: lang, text: strings.Join(cur, "\n")})
		cur = nil
	}
	for _, l := range lines {
		if strings.HasPrefix(strings.TrimSpace(l), "```") {
			if !inCode {
				flush(false, "")
				inCode = true
				lang = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(l), "```"))
				if lang == "" {
					lang = "code"
				}
			} else {
				flush(true, lang)
				inCode = false
				lang = ""
			}
			continue
		}
		cur = append(cur, l)
	}
	flush(inCode, lang)
	return segs
}

func codeLine(c string) string {
	const cw = 66
	return "  " + fg(AccentDim) + CodeBar + Reset + bg(CodeBg) + fg(Text) + " " + padTo(c, cw) + " " + Reset
}

func renderUserLive(text string) []string {
	return []string{"  " + fg(Accent) + Bold + UserGlyph + Reset + " " +
		fg(Text) + text + Reset + fg(Accent) + CursorBar + Reset}
}

func renderUserCommitted(text string) []string {
	return []string{"  " + fg(AccentDim) + UserGlyph + Reset + " " + fg(Text) + text + Reset}
}

func renderThinking(content string, cursor bool) []string {
	out := []string{"  " + fg(AccentDim) + Italic + ThinkGlyph + " thinking" + Reset}
	body := wrapText(content, wrapCol-2)
	if len(body) == 0 {
		if cursor {
			out = append(out, "    "+breathingFg(AccentDim, Accent, 2.0)+CursorBar+Reset)
		}
		return out
	}
	for i, l := range body {
		line := "    " + fg(Muted) + Italic + l + Reset
		if cursor && i == len(body)-1 {
			line += breathingFg(AccentDim, Accent, 2.0) + CursorBar + Reset
		}
		out = append(out, line)
	}
	return out
}

func renderAgentResponse(content string, streaming bool) []string {
	glyphColor := fg(AccentDim)
	if streaming {
		glyphColor = breathingFg(AccentDim, Accent, 1.0)
	}
	var out []string
	first := false
	emit := func(prefix, body string) {
		if !first {
			out = append(out, "  "+glyphColor+AgentGlyph+Reset+" "+body)
			first = true
		} else {
			out = append(out, "    "+body)
		}
	}
	for _, seg := range splitFences(content) {
		if seg.code {
			if !first {
				out = append(out, "  "+glyphColor+AgentGlyph+Reset)
				first = true
			}
			out = append(out, "  "+Dim+fg(DimRgb)+"· "+seg.lang+Reset)
			for _, cl := range strings.Split(strings.TrimRight(seg.text, "\n"), "\n") {
				out = append(out, codeLine(cl))
			}
		} else {
			for _, raw := range wrapText(seg.text, wrapCol) {
				emit("", fg(Text)+raw+Reset)
			}
		}
	}
	if !first {
		out = append(out, "  "+glyphColor+AgentGlyph+Reset)
	}
	return out
}

func renderRunning(shimmer int) string {
	const word = "running"
	var b strings.Builder
	for i, r := range word {
		if i == shimmer {
			b.WriteString(fg(Text) + string(r) + Reset)
		} else {
			b.WriteString(Dim + fg(DimRgb) + string(r) + Reset)
		}
	}
	return b.String()
}

func renderBlock(b Block) []string {
	switch b.Kind {
	case BlockUserLive:
		return renderUserLive(b.Text)
	case BlockUserCommitted:
		return renderUserCommitted(b.Text)
	case BlockAgentThinking:
		return renderThinking(b.Text, b.Cursor)
	case BlockAgentResponse:
		return renderAgentResponse(b.Text, b.Streaming)
	case BlockCodeBlock:
		out := []string{"  " + Dim + fg(DimRgb) + "· " + b.Lang + Reset}
		for _, l := range b.Lines {
			out = append(out, codeLine(l))
		}
		return out
	case BlockToolHeader:
		return []string{"  " + bg(Panel) + fg(AccentDim) + ToolBar + " " + b.Text + "          " + Reset}
	case BlockToolCommand:
		return []string{"  " + bg(Panel) + fg(DimRgb) + ToolBar + " " + fg(Text) + "$ " + b.Text + "          " + Reset}
	case BlockToolExecuting:
		return []string{"  " + fg(DimRgb) + ToolBar + " " + fg(Accent) + b.Spinner + Reset + " " +
			renderRunning(b.Shimmer) + " " + fg(Text) + fmt.Sprintf("(%.1fs)", b.Elapsed) + Reset}
	case BlockToolOutput:
		var out []string
		for _, l := range b.Lines {
			for _, w := range wrapText(l, wrapCol) {
				out = append(out, "  "+bg(Panel)+fg(DimRgb)+ToolBar+" "+padTo(w, 68)+Reset)
			}
		}
		return out
	case BlockError:
		return []string{"  " + fg(Error) + Bold + ErrorGlyph + " " + b.Text + Reset}
	}
	return nil
}

func renderSeparator() []string {
	return []string{"", "  " + Dim + fg(DimRgb) + "─────" + Reset, ""}
}

// ===== ANIMATIONS & LIVE REGION =====

// LiveRegion redraws a bottom region in place; committed content scrolls above it.
type LiveRegion struct {
	mu    sync.Mutex
	out   *bufio.Writer
	lines int
}

func newLiveRegion() *LiveRegion {
	return &LiveRegion{out: bufio.NewWriter(os.Stdout)}
}

func (lr *LiveRegion) draw(content string) {
	var b strings.Builder
	b.WriteString(BeginSync)
	if lr.lines > 0 {
		b.WriteString("\r" + MoveUp(lr.lines))
	}
	b.WriteString(ClearToEnd)
	b.WriteString(content)
	b.WriteString(EndSync)
	lr.out.WriteString(b.String())
	lr.out.Flush()
	lr.lines = strings.Count(content, "\n")
}

func (lr *LiveRegion) Draw(content string) {
	lr.mu.Lock()
	defer lr.mu.Unlock()
	lr.draw(content)
}

// Commit freezes the current live content as permanent output and resets the region.
func (lr *LiveRegion) Commit(content string) {
	lr.mu.Lock()
	defer lr.mu.Unlock()
	lr.draw(content)
	lr.out.WriteString("\n")
	lr.out.Flush()
	lr.lines = 0
}

// Print writes permanent output directly below the (empty) live region.
func (lr *LiveRegion) Print(s string) {
	lr.mu.Lock()
	defer lr.mu.Unlock()
	lr.out.WriteString(s + "\n")
	lr.out.Flush()
}

func renderIdle() []string {
	phase := int(secsSinceStart()/0.15) % 4
	dots := strings.Repeat(".", phase)
	return []string{"  " + breathingFg(AccentDim, Accent, 1.0) + BreathDot + Reset + " " +
		fg(DimRgb) + Italic + "thinking" + dots + Reset}
}

func buildLiveRegion(s *TurnState) string {
	s.Lock()
	defer s.Unlock()
	var lines []string

	if !s.TokensSeen && len(s.ToolCalls) == 0 && len(s.Sections) == 0 {
		return strings.Join(renderIdle(), "\n")
	}

	last := len(s.Sections) - 1
	for i, sec := range s.Sections {
		content := sec.Content.String()
		if sec.Kind == 0 {
			cursor := !s.StreamDone && s.State == Thinking && i == last
			lines = append(lines, renderBlock(Block{Kind: BlockAgentThinking, Text: content, Cursor: cursor})...)
		} else {
			streaming := !s.StreamDone && s.State == Normal && i == last && len(s.ToolCalls) == 0
			lines = append(lines, renderBlock(Block{Kind: BlockAgentResponse, Text: content, Streaming: streaming})...)
		}
	}

	for _, tc := range s.ToolCalls {
		lines = append(lines, renderBlock(Block{Kind: BlockToolHeader, Text: tc.Name})...)
		lines = append(lines, renderBlock(Block{Kind: BlockToolCommand, Text: tc.Command})...)
		if tc.Executing {
			frame := BrailleFrames[int(secsSinceStart()/0.08)%len(BrailleFrames)]
			shimmer := int(secsSinceStart()/0.12) % len("running")
			lines = append(lines, renderBlock(Block{
				Kind:    BlockToolExecuting,
				Spinner: frame,
				Shimmer: shimmer,
				Elapsed: time.Since(tc.Started).Seconds(),
			})...)
		}
		if tc.Done && strings.TrimSpace(tc.Output) != "" {
			outLines := strings.Split(strings.TrimRight(tc.Output, "\n"), "\n")
			lines = append(lines, renderBlock(Block{Kind: BlockToolOutput, Lines: outLines})...)
		}
	}
	return strings.Join(lines, "\n")
}

func animate(state *TurnState, lr *LiveRegion, stop, done chan struct{}) {
	t := time.NewTicker(33 * time.Millisecond)
	defer t.Stop()
	defer close(done)
	for {
		select {
		case <-stop:
			return
		case <-t.C:
			lr.Draw(buildLiveRegion(state))
		}
	}
}

// ===== HTTP + SSE =====

const endpoint = "http://localhost:11434/v1/chat/completions"

var model = func() string {
	if m := os.Getenv("AGENT_MODEL"); m != "" {
		return m
	}
	return "llama3.2"
}()

type sseChunk struct {
	Choices []struct {
		Delta struct {
			Content   string `json:"content"`
			ToolCalls []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
}

type chatRequest struct {
	Model    string     `json:"model"`
	Messages []Message  `json:"messages"`
	Stream   bool       `json:"stream"`
	Tools    []toolSpec `json:"tools,omitempty"`
}

type toolSpec struct {
	Type     string `json:"type"`
	Function struct {
		Name        string         `json:"name"`
		Description string         `json:"description"`
		Parameters  map[string]any `json:"parameters"`
	} `json:"function"`
}

func bashToolSpec() toolSpec {
	var t toolSpec
	t.Type = "function"
	t.Function.Name = "bash"
	t.Function.Description = "Run a bash command and return its combined stdout/stderr."
	t.Function.Parameters = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"command": map[string]any{"type": "string", "description": "The shell command to execute."},
		},
		"required": []string{"command"},
	}
	return t
}

type accTool struct {
	id   string
	name string
	args strings.Builder
}

// streamChat performs one streaming completion, updating state for display.
// It returns the assistant Message and whether tool calls were requested.
func streamChat(ctx context.Context, state *TurnState, messages []Message) (Message, bool, error) {
	reqBody := chatRequest{Model: model, Messages: messages, Stream: true, Tools: []toolSpec{bashToolSpec()}}
	payload, err := json.Marshal(reqBody)
	if err != nil {
		return Message{}, false, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", endpoint, bytes.NewReader(payload))
	if err != nil {
		return Message{}, false, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return Message{}, false, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return Message{}, false, fmt.Errorf("http %d: %s", resp.StatusCode, strings.TrimSpace(string(b)))
	}

	// Begin a fresh parser phase but keep prior sections for display.
	state.Lock()
	state.State = Normal
	state.TagBuffer.Reset()
	state.Unlock()

	var raw strings.Builder
	accs := map[int]*accTool{}
	var order []int

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 1<<20), 1<<20)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if strings.TrimSpace(data) == "[DONE]" {
			break
		}
		var chunk sseChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue
		}
		if len(chunk.Choices) == 0 {
			continue
		}
		delta := chunk.Choices[0].Delta
		if delta.Content != "" {
			raw.WriteString(delta.Content)
			state.Lock()
			state.TokensSeen = true
			ProcessToken(state, delta.Content)
			state.Unlock()
		}
		for _, tc := range delta.ToolCalls {
			a := accs[tc.Index]
			if a == nil {
				a = &accTool{}
				accs[tc.Index] = a
				order = append(order, tc.Index)
			}
			if tc.ID != "" {
				a.id = tc.ID
			}
			if tc.Function.Name != "" {
				a.name = tc.Function.Name
			}
			a.args.WriteString(tc.Function.Arguments)
		}
	}
	if err := scanner.Err(); err != nil && ctx.Err() == nil {
		return Message{}, false, err
	}

	state.Lock()
	state.flushBuffer()
	state.Unlock()

	asMsg := Message{Role: "assistant", Content: raw.String()}
	if len(order) == 0 {
		return asMsg, false, nil
	}

	for _, idx := range order {
		a := accs[idx]
		name := a.name
		if name == "" {
			name = "bash"
		}
		var args struct {
			Command string `json:"command"`
		}
		_ = json.Unmarshal([]byte(a.args.String()), &args)

		var rtc RespToolCall
		rtc.ID = a.id
		rtc.Type = "function"
		rtc.Function.Name = name
		rtc.Function.Arguments = a.args.String()
		asMsg.ToolCalls = append(asMsg.ToolCalls, rtc)

		state.Lock()
		state.ToolCalls = append(state.ToolCalls, ToolCall{ID: a.id, Name: name, Command: args.Command})
		state.Unlock()
	}
	return asMsg, true, nil
}

// ===== BASH TOOL =====

func runBash(ctx context.Context, command string) string {
	cmd := exec.CommandContext(ctx, "sh", "-c", command+" 2>&1")
	var buf bytes.Buffer
	cmd.Stdout = &buf
	cmd.Stderr = &buf
	err := cmd.Run()
	out := buf.String()
	if err != nil && strings.TrimSpace(out) == "" {
		return err.Error()
	}
	return out
}

// ===== AGENT LOOP =====

var (
	cancelMu        sync.Mutex
	currentTurnFunc context.CancelFunc
	inTurn          int32
)

func setCancel(c context.CancelFunc) {
	cancelMu.Lock()
	currentTurnFunc = c
	cancelMu.Unlock()
}

func cancelCurrent() {
	cancelMu.Lock()
	if currentTurnFunc != nil {
		currentTurnFunc()
	}
	cancelMu.Unlock()
}

// runTurn drives streaming + tool execution for one user message.
func runTurn(parent context.Context, lr *LiveRegion, conversation *[]Message) {
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	setCancel(cancel)
	atomic.StoreInt32(&inTurn, 1)
	defer atomic.StoreInt32(&inTurn, 0)
	defer setCancel(nil)

	state := &TurnState{}
	stop := make(chan struct{})
	done := make(chan struct{})
	go animate(state, lr, stop, done)

	executed := 0
	for {
		asMsg, hadTools, err := streamChat(ctx, state, *conversation)
		if err != nil {
			if ctx.Err() != nil {
				break
			}
			close(stop)
			<-done
			lr.Commit(strings.Join(renderBlock(Block{Kind: BlockError, Text: err.Error()}), "\n"))
			return
		}
		*conversation = append(*conversation, asMsg)
		if !hadTools || ctx.Err() != nil {
			break
		}

		state.Lock()
		pending := append([]ToolCall(nil), state.ToolCalls[executed:]...)
		state.Unlock()

		for i := range pending {
			gi := executed + i
			state.Lock()
			state.ToolCalls[gi].Executing = true
			state.ToolCalls[gi].Started = time.Now()
			cmd := state.ToolCalls[gi].Command
			id := state.ToolCalls[gi].ID
			state.Unlock()

			output := runBash(ctx, cmd)

			state.Lock()
			state.ToolCalls[gi].Output = output
			state.ToolCalls[gi].Executing = false
			state.ToolCalls[gi].Done = true
			state.Unlock()

			*conversation = append(*conversation, Message{
				Role: "tool", Name: "bash", ToolCallID: id, Content: output,
			})
		}
		executed = len(pending) + executed
		if ctx.Err() != nil {
			break
		}
	}

	state.Lock()
	state.StreamDone = true
	state.Unlock()

	close(stop)
	<-done
	lr.Commit(buildLiveRegion(state))
}

// ===== MAIN =====

func banner() string {
	return "  " + fg(Accent) + "╭─ agent · " + model + " ─────────────────────────────────" + Reset
}

func closingBanner() string {
	return "  " + fg(Accent) + "╰─────────────────────────────────" + Reset
}

// readLine reads a user line in raw mode, rendering UserLive as a live region.
// Returns (line, eof).
func readLine(lr *LiveRegion, keys <-chan byte) (string, bool) {
	var buf []byte
	lr.Draw(strings.Join(renderUserLive(""), "\n"))
	for {
		b, ok := <-keys
		if !ok {
			return "", true
		}
		switch b {
		case '\r', '\n':
			line := string(buf)
			lr.Commit(strings.Join(renderUserCommitted(line), "\n"))
			return line, false
		case 127, 8: // backspace
			if len(buf) > 0 {
				_, sz := utf8.DecodeLastRune(buf)
				buf = buf[:len(buf)-sz]
			}
		case 4: // Ctrl+D
			if len(buf) == 0 {
				return "", true
			}
		case 3: // Ctrl+C clears the current line
			buf = buf[:0]
		default:
			if b >= 32 || b >= 0x80 {
				buf = append(buf, b)
			}
		}
		lr.Draw(strings.Join(renderUserLive(string(buf)), "\n"))
	}
}

func main() {
	fd := int(os.Stdin.Fd())
	oldState, err := term.MakeRaw(fd)
	if err != nil {
		fmt.Fprintln(os.Stderr, "failed to enter raw mode:", err)
		os.Exit(1)
	}

	lr := newLiveRegion()
	cleanup := func() {
		term.Restore(fd, oldState)
		os.Stdout.WriteString(ShowCursor + Reset)
	}
	defer func() {
		if r := recover(); r != nil {
			cleanup()
			fmt.Fprintln(os.Stderr, "panic:", r)
			os.Exit(1)
		}
		cleanup()
	}()

	os.Stdout.WriteString(HideCursor)
	lr.Print(banner())
	lr.Print("")

	// Single stdin reader: routes Ctrl+C to cancel during a turn, else forwards keys.
	keys := make(chan byte, 256)
	go func() {
		one := make([]byte, 1)
		for {
			n, err := os.Stdin.Read(one)
			if err != nil || n == 0 {
				close(keys)
				return
			}
			b := one[0]
			if atomic.LoadInt32(&inTurn) == 1 {
				if b == 3 {
					cancelCurrent()
				}
				continue // drop other keystrokes mid-turn
			}
			select {
			case keys <- b:
			default:
			}
		}
	}()

	// SIGINT backup (raw mode usually delivers Ctrl+C as a byte instead).
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt)
	go func() {
		for range sigCh {
			cancelCurrent()
		}
	}()

	conversation := []Message{
		{Role: "system", Content: "You are a precise coding assistant with access to a bash tool. " +
			"Use the bash tool to inspect or modify the system when helpful. Keep answers concise."},
	}

	ctx := context.Background()
	for {
		line, eof := readLine(lr, keys)
		if eof || strings.TrimSpace(line) == "exit" {
			break
		}
		if strings.TrimSpace(line) == "" {
			continue
		}
		conversation = append(conversation, Message{Role: "user", Content: line})
		runTurn(ctx, lr, &conversation)
		for _, l := range renderSeparator() {
			lr.Print(l)
		}
	}

	lr.Print("")
	lr.Print(closingBanner())
}
