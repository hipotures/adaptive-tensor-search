# Use jq -nr and pass the bank-NNN.json files for one attempt in generation order.
# The first eight columns match the December 29 AB export.
inputs |
.generation as $g | .chosen as $rows |
if ($rows|type) != "array" or .mode != $mode or .memory_window != ({"guided":0,"guided-1":1,"guided-4":4}[$mode]) or
   .replacements != ($rows|length) or
   .memory_changed != ([$rows[] | select(.child != .choice_0)]|length) or
   .one_vs_four_different != ([$rows[] | select(.choice_1 != .choice_4)]|length) or
   (.memory_window as $w | .memory_relaxed != ([$rows[] | select(.return_depth > 0 and .return_depth <= $w)]|length))
then error("inconsistent decision counters in \($name) generation \($g)") else . end |
$rows[] | [$name,$g,.index,.parent,.child,(if .outside then 1 else 0 end),
  (if .transported then 1 else 0 end),(if .exploration then 1 else 0 end),
  .history_len,.return_depth,.choice_0,.choice_1,.choice_4] | @tsv
