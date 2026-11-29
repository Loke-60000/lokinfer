# Turns on the lanes (preemption to disk)

When more conversations want to decode than the KV pool or the lanes can hold, the server can let them take turns.
A reply that has had its turn is parked on disk, and the request that waited longest takes its lane. The parked
reply comes back later and goes on with exactly the tokens it would have produced without the pause. Every request
keeps its full context, so a busy server is slower per request but keeps serving all of them.

The feature is off by default. `TENSORFOLD_PREEMPT_TURN=<tokens>` turns it on and sets the length of a turn. `0` or
unset keeps the behaviour described in the next section. It has an effect only on a backend that can park a stream.

## How requests wait without it

1. A request is admitted when a lane is free and the pool can promise pages for its whole prompt, its whole
   `max_tokens` and one drafted window. The promise is made at admission, so a decoding reply never asks for pages
   later and is never stopped for memory.
2. If the request at the head of the queue does not fit, it waits. Smaller requests behind it may start while the
   replies that were running before it keep running. After that, nothing passes it.
3. If the backend runs out of memory while a prompt is still going in, the request goes back to the front of the
   queue and starts again later. Prompt states kept in the pool make that second start cheaper. This is counted in
   `requests_requeued_total`.
4. Once a reply has its first token, it keeps its lane and its pages until it ends. A long reply can hold a lane
   for minutes while other requests wait.

## When a reply parks, and which one

A reply parks only when all of these are true:

- A foreground request waits for a lane or for pool room, or a parked reply waits to come back and cannot.
- No other hold is in force, such as memory pressure or a disk flush.
- A running reply has emitted at least one turn of tokens since it last started or came back.

The reply that parks is the one whose turn began first. This gives round-robin order. A reply that is still taking
its prompt never parks, and neither does a reply that is held because its client reads too slowly.

The next reply or request to run is the one that has waited longest. A parked reply counts from the moment it
parked, and a new request counts from the moment it arrived. A request that arrived before a reply parked goes first.
Because every waiting request is ahead of everything that started waiting after it, and every running reply gives
its lane up after one turn when someone waits, no request waits forever. With L lanes and W requests ahead of it, a
request waits about W / L turns plus the disk time.

A parked reply needs its full promise again to come back (its prompt, its `max_tokens` and a drafted window). It
waits until the pool can make that promise.

## Turn length

A park writes the reply's recurrent state, about 110 MiB per stream on Flash Next, whatever the turn length. The KV
rows add about 14 KB per token (twelve attention layers and the drafting head, fp8). The turn length decides how
often that fixed cost is paid. 1024 tokens is a good start; 256 tokens gives faster rotation and four times the disk
writes.

These estimates use about 200 tokens per second in total across 15 streams. They assume the SSD sustains about
3 GB/s for writes and 5 GB/s for reads, and both figures still need a measurement on the DGX Spark.

| Turn | Parks per second | Written per day at full load | Engine stall if the copy blocks | Stall with the copy beside decoding |
| --- | --- | --- | --- | --- |
| 256 | 0.8 | about 8 TiB | about 8% | under 1% |
| 1024 | 0.2 | about 2 TiB | about 2% | under 1% |

## What a park writes

A park record is a kept state of the conversation at its current position, in the same format the disk tier uses
for prompt states:

- **Row blocks.** Every full block of 256 rows that only this reply holds is written as a block file. A block file
  is named by a hash of the model identity, the tokens up to its end and which of those rows were decoded. A block
  that is already on disk is never written again. KV rows below a reply's position never change, so each park
  writes only the blocks completed since the last one.
- **The record's own file.** It holds the recurrent and convolution states, the n-gram tail, the drafting head's
  buffers and the rows of the last, partly filled block. It is written at every park.

A record keeps the decoded rows exactly as decoding wrote them. Nothing is computed again when the reply comes back.

### Shared prompt pages

A reply often starts from a prompt prefix that the prompt store keeps on shared pages, for example a system prompt and
tool list that many agents share. A parked reply keeps its hold on those pages. They stay in the pool, shared as
before, and cost the pool nothing extra. Only the private tail moves to disk. The private tail is the rest of the
prompt, the reply's rows and the recurrent state. When the reply comes back, the shared pages are mapped again and
only the private tail is read.

### Sealing

When `TENSORFOLD_ROWS_KEY_FILE` is set, records are sealed with AES-256-GCM like every other file of the disk tier.
A record that fails its check is not used. Its request ends with an error and no wrong token is sent.

### Write budget

Parks do not count against `--learn-daily-gib`. They have their own daily allowance instead, for these reasons:

- Learning writes are speculative. A kept prompt state may never be read again. A park record is always read back
  unless its request is cancelled, and each write keeps a request moving.
- One shared budget would let a busy hour of parking stop learning for the rest of the day, or let learning stop
  parking. The two features must not starve each other.
- The SSD still needs a limit. A 4 TB drive rated for about 2,400 TB written over five years can take about 1.3 TB a
  day. The proposed default for parks is 1 TiB a day. Together with the learning default of 32 GiB, the total stays
  under that rating.

Records are deleted when their reply comes back for the last time or ends. They take space only while replies wait.
At 30 parked agents with long chats, that is about 12 GB. A park is refused when the free space would go under
`--learn-min-free-gib`.

### When the disk is full or the allowance is spent

A refused park leaves the reply where it was, and it keeps running. Requests then wait as they do without the
feature. The server tries to park again after 10 seconds. Each refusal writes one warning to the log.

## Coming back

Parked replies come back in the order they parked, interleaved with new requests by arrival time. The record of the
next reply in line is read into memory while the others decode. When a lane and room free up, the copy back into the
pool waits for memory only, not for the disk. If the read is not in yet, the lane waits for it and no later request
takes it.

## Why the tokens stay the same

1. The reply's host state never leaves memory: its tokens, sampler, grammar, stop checks and logprobs. Only the
   device caches move.
2. The record holds every byte the next forward pass reads for this reply. That is the KV rows of every attention
   layer and the drafting head for every position so far, the recurrent and convolution states and the n-gram tail.
   They come back bit for bit. A sealed record that was changed fails its check and is not used.
3. The rows come back on different pages. Attention reads rows through the reply's page table, so the values it
   reads are the same.
4. The reply comes back with no drafts held. Drafts change the speed, not the tokens. Each token is drawn from the
   model's own row at its position, and a sampled draw is keyed by the request's seed and the position.
5. One condition remains. A reply's tokens must not depend on which other replies share its batch, because turns
   change the batch. An unpreempted run under changing load needs the same property, and the GPU test below checks
   it directly.

## Metrics

- `requests_parked_total` counts parks.
- `preemptions_total` now also counts parks, beside requeues and background passes that yielded.

## On the GPU (Flash Next)

A Flash Next stream holds a lane, a page table, its pages in the pool, and one contiguous run of pages for its
recurrent states and drafting buffers. A park and a return do the following.

**Park**, between two rounds, with no step in flight for the stream:

1. Split the stream's pages into shared pages (the prompt store also holds them) and private pages.
2. Copy the private pages that hold full blocks not yet on disk, the partly filled last page and the whole run to a
   staging buffer, on a copy stream. The copy waits on an event recorded after the stream's last forward pass.
3. Free the lane and the private pages only after the copy's event has completed. The pool already keeps pages that
   a stream gave back until their readers are done, and the same mechanism covers this.
4. A writer thread writes the staged bytes as block files and the record's own file, sealed when a key is set. It
   reports done or refused. On a refusal before the pages are freed, the stream stays where it was.

**Return:**

1. Read the record into staging ahead of time, while the reply waits in line.
2. Open a lane with its run and pages for the full promise, adopting the shared pages the reply still holds.
3. Copy the staged rows into the private pages and the run, on the copy stream, then upload the page table.
4. Before the stream's next forward pass, make the compute stream wait on the copy's event. The lane opens as a new
   stream's lane does, so graphs captured for the old lane are not used again.

On the GB10 the device and the host share one memory, so the staging copy is a memory copy, not a PCIe transfer.
The time that counts is the SSD time, and it overlaps with the other streams' decoding.

## Status

The scheduler is built and tested on the host with a fake backend. Those tests check that more requests than fit all
finish with replies identical to running alone, that no request starves, and that a park writes only new rows.
They also cover a refused park, a slow read and a cancel while parked. The Flash Next copy and the disk writer
described above are not built yet, and neither is the separate daily allowance. Until they are, the setting has no
effect on Flash Next.
