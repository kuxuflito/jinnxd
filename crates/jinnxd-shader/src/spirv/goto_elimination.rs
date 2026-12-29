//! Goto elimination rewrites branches between structured AST scopes.
use super::structured_program::*;

impl StructuredFunction {
    fn level(&self, node: usize) -> usize {
        let mut level = 0;
        let mut current = Some(node);
        while let Some(node) = current {
            level += 1;
            current = self.parent(node);
        }
        level
    }

    fn directly_related(
        &mut self,
        left: usize,
        right: usize,
        left_level: usize,
        right_level: usize,
    ) -> bool {
        if left_level == right_level {
            return false;
        }
        let (mut block, mut level, other, other_level) = if left_level > right_level {
            (Some(left), left_level, right, right_level)
        } else {
            (Some(right), right_level, left, left_level)
        };
        while level >= other_level {
            let Some(current) = block else { break };
            if current == other {
                return true;
            }
            block = self.parent(current);
            let Some(next) = level.checked_sub(1) else {
                break;
            };
            level = next;
        }
        false
    }

    fn indirectly_related(
        &mut self,
        left: usize,
        right: usize,
        left_level: usize,
        right_level: usize,
    ) -> bool {
        !(left == right || self.directly_related(left, right, left_level, right_level))
    }

    /// Eliminates every goto, last goto first.
    pub(super) fn eliminate(&mut self, mut gotos: Vec<Goto>) -> Option<()> {
        for index in (0..gotos.len()).rev() {
            let (remaining, rest) = gotos.split_at_mut(index);
            let statement = &mut rest[0];
            let mut goto_block = self.parent(statement.goto)?;
            let mut label_block = self.parent(statement.label)?;
            let mut goto_level = self.level(goto_block);
            let mut label_level = self.level(label_block);
            if self.indirectly_related(goto_block, label_block, goto_level, label_level) {
                let mut related = goto_block;
                let mut related_level = goto_level;
                loop {
                    related = self.parent(related)?;
                    related_level -= 1;
                    if self.directly_related(related, label_block, related_level, label_level) {
                        break;
                    }
                }
                self.move_outward(statement, goto_level, related_level, remaining)?;
                goto_block = related;
                goto_level = related_level;
                if let Some(previous) = self.previous(statement.goto)
                    && self.is_block(previous, BlockKind::Else)
                {
                    // The label may now be inside the new else block; then the
                    // label precedes the goto and only a loop can reach it.
                    label_block = self.parent(statement.label)?;
                    label_level = self.level(label_block);
                    if !self.indirectly_related(previous, label_block, goto_level + 1, label_level)
                    {
                        statement.is_loop = true;
                    }
                }
            }
            if self.directly_related(goto_block, label_block, goto_level, label_level) {
                if goto_level > label_level {
                    self.move_outward(statement, goto_level, label_level, remaining)?;
                } else {
                    if statement.is_loop {
                        self.lift(statement)?;
                    }
                    self.move_inward(statement)?;
                }
            }
            goto_block = self.parent(statement.goto)?;
            if statement.is_loop {
                self.enclose_do_while(statement, goto_block, statement.label)?;
            } else {
                let next = self.next(statement.goto);
                self.enclose(
                    goto_block,
                    BlockKind::If,
                    Some(statement.condition),
                    next,
                    Some(statement.label),
                )?;
            }
            self.remove(statement.goto)?;
        }
        Some(())
    }

    fn lift(&mut self, statement: &mut Goto) -> Option<()> {
        let block = self.parent(statement.goto)?;
        let label_block = self.parent(statement.label)?;
        let path = self.backwards_path(block, label_block)?;
        let mut first = *path.last()?;
        if self.is_block(first, BlockKind::Else) {
            first = self
                .previous(first)
                .filter(|&p| self.is_block(p, BlockKind::If))?;
        }
        let loop_block = self.enclose_do_while(statement, block, first)??;
        self.remove(statement.goto)?;
        self.add_first(loop_block, statement.goto);
        statement.is_loop = false;
        Some(())
    }

    fn child_in(&self, ancestor: usize, mut node: usize) -> Option<usize> {
        while let Some(parent) = self.parent(node) {
            if parent == ancestor {
                return Some(node);
            }
            node = parent;
        }
        None
    }

    fn before_else(&self, node: usize) -> Option<usize> {
        if self.is_block(node, BlockKind::Else) {
            self.previous(node)
                .filter(|&previous| self.is_block(previous, BlockKind::If))
        } else {
            Some(node)
        }
    }

    /// Computes the exclusive end node for an `Else` block starting at `next`,
    /// stopping before any forward target of `origin` in `[next..)`, or `None`
    /// when `statement`'s target is in `block` but not reachable in `[next..)`.
    fn else_end(
        &self,
        block: usize,
        origin: usize,
        statement: &Goto,
        remaining: &[Goto],
        next: usize,
    ) -> Option<Option<usize>> {
        let own_stop = if !statement.is_loop
            && let Some(child) = self.child_in(block, statement.label)
        {
            Some(self.before_else(child)?)
        } else {
            None
        };
        let mut stops: Vec<usize> = own_stop.into_iter().collect();
        for other in remaining {
            if !other.is_loop
                && self.child_in(origin, other.goto).is_some()
                && let Some(child) = self.child_in(block, other.label)
                && child != origin
            {
                stops.push(self.before_else(child)?);
            }
        }
        let mut cursor = Some(next);
        let mut first_stop = None;
        let mut saw_own = own_stop.is_none();
        while let Some(node) = cursor {
            if first_stop.is_none() && stops.contains(&node) {
                first_stop = Some(node);
            }
            if own_stop == Some(node) {
                saw_own = true;
            }
            if first_stop.is_some() && saw_own {
                break;
            }
            cursor = self.next(node);
        }
        saw_own.then_some(first_stop)
    }

    fn move_outward(
        &mut self,
        statement: &Goto,
        goto_level: usize,
        label_level: usize,
        remaining: &[Goto],
    ) -> Option<()> {
        let origin = self.parent(statement.goto)?;
        let mut block = origin;
        let mut goto_level = goto_level;
        // A loop between the goto and the label's level is left with a break.
        let mut loop_block = origin;
        let mut loop_level = goto_level;
        while loop_level > label_level {
            let child = loop_block;
            loop_block = self.parent(loop_block)?;
            loop_level -= 1;
            if self.is_block(child, BlockKind::DoWhile) {
                self.enclose_single(statement, Kind::Break)?;
                self.remove(statement.goto)?;
                self.add_after(child, statement.goto)?;
                block = loop_block;
                goto_level = loop_level;
            }
        }
        // Skip the code the goto jumps over.
        let try_else = statement.unconditional
            && self.is_block(origin, BlockKind::If)
            && self.next(statement.goto).is_none();
        while goto_level > label_level {
            let next = self.next(statement.goto);
            self.enclose(block, BlockKind::If, Some(statement.condition), next, None)?;
            self.remove(statement.goto)?;
            let mut child = block;
            // The goto cannot sit between an if and its else.
            if let Some(next) = self.next(child)
                && self.is_block(next, BlockKind::Else)
            {
                child = next;
            }
            block = self.parent(block)?;
            self.add_after(child, statement.goto)?;
            goto_level -= 1;
            if try_else
                && child == origin
                && let Some(next) = self.next(statement.goto)
                && let Some(last) = self.else_end(block, origin, statement, remaining, next)
                && let Some(else_block) =
                    self.enclose(block, BlockKind::Else, None, Some(next), last)?
            {
                self.remove(statement.goto)?;
                self.add_after(else_block, statement.goto)?;
            }
        }
        Some(())
    }

    fn move_inward(&mut self, statement: &Goto) -> Option<()> {
        let mut block = self.parent(statement.goto)?;
        let label_block = self.parent(statement.label)?;
        let path = self.backwards_path(block, label_block)?;
        for &child in path.iter().rev() {
            let mut last = child;
            match self.block_kind(child) {
                Some(BlockKind::If) => {
                    // Enter the if when the goto is taken.
                    if !self.contains_combination(
                        self.condition(child),
                        true,
                        statement.condition,
                    )? {
                        let condition = self.condition(child)?;
                        let combined = self.expr(Expr::Or(condition, statement.condition));
                        self.set_condition(child, Some(combined));
                    }
                }
                Some(BlockKind::Else) => {
                    // Enter the else when the goto is taken.
                    let if_block = self
                        .previous(child)
                        .filter(|&p| self.is_block(p, BlockKind::If))?;
                    let inverse = self.not(statement.condition);
                    if !self.contains_combination(self.condition(if_block), false, inverse)? {
                        let condition = self.condition(if_block)?;
                        let combined = self.expr(Expr::And(condition, inverse));
                        self.set_condition(if_block, Some(combined));
                    }
                    last = if_block;
                }
                _ => {}
            }
            let next = self.next(statement.goto);
            self.enclose(
                block,
                BlockKind::If,
                Some(statement.condition),
                next,
                Some(last),
            )?;
            self.remove(statement.goto)?;
            self.add_first(child, statement.goto);
            block = child;
        }
        Some(())
    }

    /// Whether `condition` already has `new` combined by OR (`or`) or AND along its left-nested
    /// chain.
    fn contains_combination(
        &mut self,
        condition: Option<usize>,
        or: bool,
        new: usize,
    ) -> Option<bool> {
        let mut current = condition;
        while let Some(expr) = current {
            let (left, right, is_or) = match self.exprs[expr] {
                Expr::Or(left, right) => (left, right, true),
                Expr::And(left, right) => (left, right, false),
                _ => break,
            };
            if is_or == or && self.same_condition(Some(right), Some(new)) {
                return Some(true);
            }
            current = Some(left);
        }
        Some(false)
    }

    /// Condition identity, looking through one negation on both sides.
    fn same_condition(&self, left: Option<usize>, right: Option<usize>) -> bool {
        if let Some(left) = left
            && let Expr::Not(left) = self.exprs[left]
        {
            return match right.map(|right| self.exprs[right]) {
                Some(Expr::Not(right)) => left == right,
                _ => false,
            };
        }
        left == right
    }

    fn enclose_do_while(
        &mut self,
        statement: &Goto,
        block: usize,
        first: usize,
    ) -> Option<Option<usize>> {
        if self.is_block(block, BlockKind::DoWhile) && self.first(block) == Some(first) {
            // A continue is needed unless the goto ends the loop with the
            // loop's own condition.
            if self.next(statement.goto).is_some()
                || self.condition(block) != Some(statement.condition)
            {
                self.enclose_single(statement, Kind::Continue)?;
            }
            if !self.contains_combination(self.condition(block), true, statement.condition)? {
                let condition = self.condition(block)?;
                let combined = self.expr(Expr::Or(condition, statement.condition));
                self.set_condition(block, Some(combined));
            }
            return Some(Some(block));
        }
        self.enclose(
            block,
            BlockKind::DoWhile,
            Some(statement.condition),
            Some(first),
            Some(statement.goto),
        )
    }

    /// Adds `if (flag) break;` or `if (flag) continue;` after the goto.
    fn enclose_single(&mut self, statement: &Goto, kind: Kind) -> Option<()> {
        let block = self.new_block(BlockKind::If, Some(statement.condition));
        self.add_after(statement.goto, block)?;
        let node = self.node(kind);
        self.add_first(block, node);
        Some(())
    }

    /// Moves the nodes from `first` up to (not including) `last` into a new
    /// block; an `if` runs when the condition is false. None inside: nothing
    /// to enclose.
    fn enclose(
        &mut self,
        block: usize,
        kind: BlockKind,
        condition: Option<usize>,
        first: Option<usize>,
        last: Option<usize>,
    ) -> Option<Option<usize>> {
        if first == last {
            return Some(None);
        }
        let condition = if kind == BlockKind::If {
            Some(self.not(condition?))
        } else {
            condition
        };
        let first = first?;
        if self.next(first) == last
            && self.is_block(first, kind)
            && self.same_condition(self.condition(first), condition)
        {
            return Some(Some(first));
        }
        if self.parent(first) != Some(block) {
            return None;
        }
        let new = self.new_block(kind, condition);
        self.add_before(first, new)?;
        let mut current = Some(first);
        while current != last {
            let node = current?;
            current = self.next(node);
            self.remove(node)?;
            self.add(new, node);
        }
        Some(Some(new))
    }

    fn backwards_path(&mut self, top: usize, bottom: usize) -> Option<Vec<usize>> {
        let mut path = Vec::new();
        let mut block = bottom;
        while block != top {
            path.push(block);
            block = self.parent(block)?;
        }
        Some(path)
    }
}
