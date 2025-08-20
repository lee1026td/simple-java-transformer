package transformer.eval;

import datastruct.Matrix;
import net.initializer.Initializer;
import transformer.Transformer;
import transformer.modules.Masks;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class Eval {

    public static int[] greedyDecode(Transformer model,
                                     int[] srcIds,
                                     int bosId, int eosId, int padId,
                                     int maxLength) {

        Matrix encSelfMask = Masks.makePadMask(srcIds, padId);

        int[] decIn = new int[]{bosId};
        List<Integer> out = new ArrayList<>();

        for(int step=0;step<maxLength;step++) {
            // Decoder Masks
            Matrix causalMask = Masks.makeCausalMask(decIn.length);
            Matrix decPadMask = Masks.makePadMask(decIn, padId);
            Matrix decSelfMask = causalMask.addMat(decPadMask);
            Matrix crossMask = Masks.makeCrossPadMask(decIn.length, srcIds, padId);

            // Forward
            Matrix logits = model.forward(srcIds, decIn, encSelfMask, decSelfMask, crossMask, false);

            // Greedy (argmaxRow)
            int tLast = logits.getRowDim() - 1;
            int pred = argmaxRow(logits, tLast);

            if(eosId >= 0 && pred == eosId) break;
            out.add(pred);

            // append predicted token to decoder input
            decIn = append(decIn, pred);
        }

        int[] generated = new int[out.size()];
        for(int i=0;i<out.size();i++) generated[i] = out.get(i);

        return generated;
    }

    public static double sequenceMatchRate(int[] target, int[] generated, int padId, int eosId) {
        int[] tgtTrim = trimUntilPadOrEos(target, padId, eosId);
        int[] genTrim = trimUntilPadOrEos(generated, padId, eosId);

        int T = Math.min(tgtTrim.length, genTrim.length);
        if(T == 0) return 0.0;
        int ok = 0;

        for(int i=0;i<T;i++) if(tgtTrim[i] == genTrim[i]) ok++;
        return (double) ok / T;
    }

    private static int[] trimUntilPadOrEos(int[] arr, int padId, int eosId) {
        List<Integer> out = new ArrayList<>();

        for(int a : arr) {
            if(a == padId) break;
            if(eosId >= 0 && a == eosId) break;
            out.add(a);
        }

        return out.stream().mapToInt(i -> i).toArray();
    }

    private static int argmaxRow(Matrix logits, int t) {
        int V = logits.getColDim();
        int arg = 0;
        double best = logits.get(t, 0);

        for(int v=1;v<V;v++) {
            double z = logits.get(t, v);
            if(z > best) {
                best = z;
                arg = v;
            }
        }
        return arg;
    }

    private static int[] append(int[] arr, int x) {
        int[] r = Arrays.copyOf(arr, arr.length + 1);
        r[arr.length] = x;
        return r;
    }


}
