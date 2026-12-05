import java.io.FileWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.runner.Description;
import org.junit.runner.JUnitCore;
import org.junit.runner.Request;
import org.junit.runner.manipulation.Filter;
import org.junit.runner.notification.Failure;
import org.junit.runner.notification.RunListener;

/**
 * Runs JUnit 4 (and JUnit 3) test methods in exactly the order given, in one JVM.
 *
 * Input: a file with one "fully.qualified.Class#method" per line. Consecutive lines of the same class
 * run as one request (so @BeforeClass/@AfterClass run once per group, as in a normal run); a method
 * that repeats inside a group starts a new group, which is how in-session re-execution is expressed.
 * Output: one "Class\tmethod\tpassed|failed|skipped\tseconds" line per executed test.
 */
public class JitterJUnit4Runner {

    static String base(String name) {
        int i = name.indexOf('[');
        return i >= 0 ? name.substring(0, i) : name;
    }

    public static void main(String[] args) throws Exception {
        List<String> ids = Files.readAllLines(Paths.get(args[0]), StandardCharsets.UTF_8);
        PrintWriter out = new PrintWriter(new FileWriter(args[1]), true);
        int i = 0;
        while (i < ids.size()) {
            String first = ids.get(i).trim();
            if (first.isEmpty()) { i++; continue; }
            String cls = first.substring(0, first.lastIndexOf('#'));
            List<String> group = new ArrayList<String>();
            while (i < ids.size() && ids.get(i).startsWith(cls + "#")) {
                String m = ids.get(i).substring(cls.length() + 1).trim();
                if (group.contains(m)) break;
                group.add(m);
                i++;
            }
            runGroup(cls, group, out);
        }
        out.close();
        System.exit(0);
    }

    static void runGroup(final String cls, final List<String> methods, final PrintWriter out) {
        Class<?> c;
        try {
            c = Class.forName(cls, false, JitterJUnit4Runner.class.getClassLoader());
        } catch (Throwable t) {
            for (String m : methods) out.println(cls + "\t" + m + "\tfailed\t0");
            return;
        }
        final Map<String, Integer> index = new HashMap<String, Integer>();
        for (int k = 0; k < methods.size(); k++) index.put(methods.get(k), k);

        Filter filter = new Filter() {
            @Override
            public boolean shouldRun(Description d) {
                if (d.getMethodName() == null) {
                    for (Description child : d.getChildren()) if (shouldRun(child)) return true;
                    return false;
                }
                return index.containsKey(base(d.getMethodName()));
            }

            @Override
            public String describe() {
                return "jitter selection";
            }
        };
        Comparator<Description> order = new Comparator<Description>() {
            int key(Description d) {
                if (d.getMethodName() != null) {
                    Integer k = index.get(base(d.getMethodName()));
                    return k == null ? Integer.MAX_VALUE : k;
                }
                int best = Integer.MAX_VALUE;
                for (Description child : d.getChildren()) best = Math.min(best, key(child));
                return best;
            }

            @Override
            public int compare(Description a, Description b) {
                return Integer.compare(key(a), key(b));
            }
        };

        final Map<Description, Long> started = new HashMap<Description, Long>();
        final Set<Description> failed = new HashSet<Description>();
        final Set<String> reported = new HashSet<String>();
        final boolean[] classFailed = {false};
        JUnitCore core = new JUnitCore();
        core.addListener(new RunListener() {
            @Override
            public void testStarted(Description d) {
                started.put(d, System.nanoTime());
            }

            @Override
            public void testFailure(Failure f) {
                if (f.getDescription().getMethodName() == null) classFailed[0] = true;
                else failed.add(f.getDescription());
            }

            @Override
            public void testAssumptionFailure(Failure f) {
                reported.add(f.getDescription().getMethodName());
                out.println(cls + "\t" + f.getDescription().getMethodName() + "\tskipped\t0");
            }

            @Override
            public void testIgnored(Description d) {
                reported.add(d.getMethodName());
                out.println(cls + "\t" + d.getMethodName() + "\tskipped\t0");
            }

            @Override
            public void testFinished(Description d) {
                if (reported.contains(d.getMethodName())) return;
                Long t0 = started.get(d);
                double secs = t0 == null ? 0 : (System.nanoTime() - t0) / 1e9;
                reported.add(d.getMethodName());
                out.println(cls + "\t" + d.getMethodName() + "\t" + (failed.contains(d) ? "failed" : "passed") + "\t" + secs);
            }
        });
        try {
            core.run(Request.aClass(c).filterWith(filter).sortWith(order));
        } catch (Throwable t) {
            classFailed[0] = true;
        }
        Set<String> seenBase = new HashSet<String>();
        for (String r : reported) if (r != null) seenBase.add(base(r));
        for (String m : methods) {
            if (!seenBase.contains(m)) out.println(cls + "\t" + m + "\t" + (classFailed[0] ? "failed" : "skipped") + "\t0");
        }
    }
}
