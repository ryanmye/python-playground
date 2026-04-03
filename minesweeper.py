import curses
import random
from collections import deque

def create_board(rows, cols, mines, first_row, first_col):
    mines_set = set()
    # Avoid placing mines near the first click
    safe = {(r, c) for r in range(max(0, first_row-1), min(rows, first_row+2))
                    for c in range(max(0, first_col-1), min(cols, first_col+2))}
    candidates = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in safe]
    for pos in random.sample(candidates, min(mines, len(candidates))):
        mines_set.add(pos)
    return mines_set

def count_adjacent(mines, row, col, rows, cols):
    count = 0
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            if dr == 0 and dc == 0:
                continue
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) in mines:
                count += 1
    return count

def flood_reveal(revealed, mines, rows, cols, row, col):
    queue = deque([(row, col)])
    while queue:
        r, c = queue.popleft()
        if (r, c) in revealed:
            continue
        revealed.add((r, c))
        if count_adjacent(mines, r, c, rows, cols) == 0:
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in revealed:
                        queue.append((nr, nc))

def chord_reveal(revealed, flagged, mines, rows, cols, row, col):
    adj_mines = count_adjacent(mines, row, col, rows, cols)
    adj_flags = sum(1 for dr in [-1,0,1] for dc in [-1,0,1]
                    if (row+dr, col+dc) in flagged)
    if adj_mines != adj_flags:
        return False, False
    hit_mine = False
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in revealed and (nr, nc) not in flagged:
                if (nr, nc) in mines:
                    hit_mine = True
                    revealed.add((nr, nc))
                else:
                    flood_reveal(revealed, mines, rows, cols, nr, nc)
    return True, hit_mine

def draw(stdscr, rows, cols, revealed, flagged, mines, cursor_row, cursor_col,
         game_over, won, mines_count):
    stdscr.clear()
    h, w = stdscr.getmaxyx()

    # Colors
    curses.init_pair(1, curses.COLOR_CYAN, curses.COLOR_BLACK)    # border/header
    curses.init_pair(2, curses.COLOR_WHITE, curses.COLOR_BLACK)   # unrevealed
    curses.init_pair(3, curses.COLOR_BLACK, curses.COLOR_WHITE)   # revealed empty
    curses.init_pair(4, curses.COLOR_RED, curses.COLOR_BLACK)     # mine/flag

    number_color_pairs = {}
    color_map = [0, curses.COLOR_BLUE, curses.COLOR_GREEN, curses.COLOR_RED,
                 curses.COLOR_MAGENTA, curses.COLOR_RED, curses.COLOR_CYAN,
                 curses.COLOR_WHITE, curses.COLOR_WHITE]
    for i, col_id in enumerate(color_map[1:], start=1):
        pair_id = 10 + i
        curses.init_pair(pair_id, col_id, curses.COLOR_BLACK)
        number_color_pairs[i] = curses.color_pair(pair_id) | curses.A_BOLD

    flags_placed = len(flagged)
    remaining = mines_count - flags_placed

    # Header
    status = f" Mines: {remaining:3d} "
    if game_over:
        status += "| BOOM! You lost! Press R to restart or Q to quit "
    elif won:
        status += "| You won! Press R to restart or Q to quit "
    else:
        status += "| WASD/arrows: move  Space: reveal  F: flag  Enter: chord "

    try:
        stdscr.addstr(0, 0, status[:w-1], curses.color_pair(1) | curses.A_BOLD)
    except curses.error:
        pass

    cell_w = 3
    start_y = 2
    start_x = 1

    for r in range(rows):
        for c in range(cols):
            y = start_y + r
            x = start_x + c * cell_w
            if y >= h - 1 or x + cell_w >= w:
                continue

            is_cursor = (r == cursor_row and c == cursor_col)
            is_revealed = (r, c) in revealed
            is_flagged = (r, c) in flagged
            is_mine = (r, c) in mines

            if is_revealed and is_mine:
                ch = " * "
                attr = curses.color_pair(4) | curses.A_BOLD
            elif is_revealed:
                n = count_adjacent(mines, r, c, rows, cols)
                if n == 0:
                    ch = "   "
                    attr = curses.color_pair(3)
                else:
                    ch = f" {n} "
                    attr = number_color_pairs.get(n, curses.color_pair(3))
            elif is_flagged:
                ch = " F "
                attr = curses.color_pair(4) | curses.A_BOLD
            elif game_over and is_mine:
                ch = " * "
                attr = curses.color_pair(4)
            else:
                ch = " . "
                attr = curses.color_pair(2)

            if is_cursor:
                attr = attr | curses.A_REVERSE

            try:
                stdscr.addstr(y, x, ch, attr)
            except curses.error:
                pass

    # Footer
    footer = " Controls: WASD/Arrows=Move  Space=Reveal  F=Flag  Enter=Chord  R=Restart  Q=Quit"
    try:
        stdscr.addstr(h - 1, 0, footer[:w-1], curses.color_pair(1))
    except curses.error:
        pass

    stdscr.refresh()

def game_loop(stdscr, rows, cols, mines_count):
    curses.curs_set(0)
    curses.start_color()
    stdscr.keypad(True)

    cursor_row, cursor_col = rows // 2, cols // 2
    revealed = set()
    flagged = set()
    mines = set()
    started = False
    game_over = False
    won = False

    while True:
        total_safe = rows * cols - mines_count
        if not game_over and started and len(revealed) == total_safe:
            won = True

        draw(stdscr, rows, cols, revealed, flagged, mines, cursor_row, cursor_col,
             game_over, won, mines_count)

        key = stdscr.getch()

        if key in (ord('q'), ord('Q')):
            break

        if key in (ord('r'), ord('R')):
            revealed = set()
            flagged = set()
            mines = set()
            started = False
            game_over = False
            won = False
            cursor_row, cursor_col = rows // 2, cols // 2
            continue

        if game_over or won:
            continue

        # Movement
        if key in (curses.KEY_UP, ord('w'), ord('W')):
            cursor_row = max(0, cursor_row - 1)
        elif key in (curses.KEY_DOWN, ord('s'), ord('S')):
            cursor_row = min(rows - 1, cursor_row + 1)
        elif key in (curses.KEY_LEFT, ord('a'), ord('A')):
            cursor_col = max(0, cursor_col - 1)
        elif key in (curses.KEY_RIGHT, ord('d'), ord('D')):
            cursor_col = min(cols - 1, cursor_col + 1)

        # Flag
        elif key in (ord('f'), ord('F')):
            pos = (cursor_row, cursor_col)
            if pos not in revealed:
                if pos in flagged:
                    flagged.remove(pos)
                else:
                    flagged.add(pos)

        # Reveal
        elif key in (ord(' '),):
            pos = (cursor_row, cursor_col)
            if pos in flagged or pos in revealed:
                continue
            if not started:
                mines = create_board(rows, cols, mines_count, cursor_row, cursor_col)
                started = True
            if pos in mines:
                revealed.add(pos)
                game_over = True
            else:
                flood_reveal(revealed, mines, rows, cols, cursor_row, cursor_col)

        # Chord (reveal neighbors when flags match count)
        elif key in (curses.KEY_ENTER, ord('\n'), ord('\r')):
            pos = (cursor_row, cursor_col)
            if pos in revealed and started:
                did_chord, hit = chord_reveal(revealed, flagged, mines, rows, cols,
                                              cursor_row, cursor_col)
                if hit:
                    game_over = True

def main():
    print("Minesweeper")
    print("-----------")
    print("Difficulty: (1) Easy 9x9/10  (2) Medium 16x16/40  (3) Hard 16x30/99")
    choice = input("Choose [1/2/3]: ").strip()
    if choice == '2':
        rows, cols, mines = 16, 16, 40
    elif choice == '3':
        rows, cols, mines = 16, 30, 99
    else:
        rows, cols, mines = 9, 9, 10

    curses.wrapper(lambda s: game_loop(s, rows, cols, mines))
    print("Thanks for playing!")

if __name__ == "__main__":
    main()
