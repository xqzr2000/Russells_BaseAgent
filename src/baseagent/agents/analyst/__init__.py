"""The data analyst: one precise question about data files, one short checked answer.

* ``agent``: ``AnalystAgent``, its prompt and tools (``read_file``, ``run_python``,
  ``submit_answer``), and the read-only ``datasets/`` links
* ``answer_format``: answer shapes from a question's guidelines; format and evidence checks
* ``sql``: the "sql" tool set (``describe_table``, ``run_sql``, ``submit_sql``) on a read-only SQLite database
"""

from baseagent.agents.analyst.agent import AnalystAgent

__all__ = ["AnalystAgent"]
